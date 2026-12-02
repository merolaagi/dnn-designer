# Changelog

## 4.48.0

- **The super agent improves its own toolkit.** When the papers state a rule
  the library cannot build, the agent now writes it: first a spec (how far a
  network is from obeying the rule, as a number) and a mock task the rule is
  true of, which are then frozen; then a network written against the frozen
  spec. The rule joins the library only through every gate, and later runs
  whose goals fit it test it again instead of rewriting it.
- **Its code cannot reach out.** Agent-written code runs only in a separate
  process, after a whitelist check: no imports, no files, no hidden
  attributes, no getattr or eval, nothing from torch that saves, loads or
  compiles. A package can only be written inside its own library folder.
- **Gates, after Raven's evolver.** A rule it wrote must pass eleven: allowed
  code; spec unchanged since it was frozen; loads; the spec catches an
  ordinary network; the task obeys its own rule and is not trivial; the
  network holds the rule with random weights; its code runs and its weights
  learn (so a network that holds the rule by outputting nothing fails); it
  can learn the task; every measurement valid; ahead of the conventional
  network in a paired test; and ahead on the sealed split. Every built-in
  winner must now also pass three: every measurement valid, its code ran,
  and ahead in a one-sided paired t-test over every size and seed.
- **A sealed split.** Every mock task has data from a seed stream that no
  decision reads. It is opened once, after the winner is chosen, at every
  size, and says whether the win carries over. A win it does not confirm is
  not counted in the headline.
- **A cheap screen.** Candidates are screened with one seed, the middle size
  and half the steps; only the best go on to the full confirmation.
- **Memory across runs.** Every finished run is filed by what happened and
  why (won, helped only with little data, cost accuracy, not true of the
  task, slimming cost accuracy, not confirmed on the sealed split). The next
  run on the same task tries proven designs first, skips designs that lost
  twice and never won, trains everything longer (the conventional network
  too) when a true rule helped only with little data, and stops slimming
  before it costs too much accuracy. Each change is shown with its reason.
- The report and its explanation cover all of it: rules it wrote with their
  gates, the screen, the sealed result by size, the gate ticks on every
  candidate, and what it learned. The Super agent page lists the rule
  library.
- `tests/test_superagent.py`: 16 checks (6 new).

## 4.47.0

- **Saathi as a connector for Claude, and Claude Duet.** Turn it on in
  Settings → Claude connector and save your public address (your Cloudflare
  one). Copy the connector's address into Claude → Settings → Connectors →
  Add custom connector. Claude can then call Saathi's agents on your Mac, as
  can Claude Duet if it uses the apps connected to your Claude account.
  - `ask_saathi`: a question or errand for Muse, in its own conversation
    called "Claude", answered by your agents (store figures, email,
    shopping, trips, bills, files).
  - `check_answer`: for a question that takes longer than about a minute.
  - `my_inbox`, `my_cart`, `my_trips` and `recent_files`: quick reads.
  - You choose which tools Claude may use.
- **Nothing through it pays, sends, cancels or deletes.** An approval Muse
  needs still waits for you in Saathi, and Claude is told it is waiting.
- **The secret in the address is the key.**
  - Only that one path is let through your public address. With the public
    address switched off, everything else stays shut.
  - A wrong secret, a GET, or the connector switched off all get "Not
    found".
  - "New address" replaces the secret at once.
  - Calls are limited to 120 an hour, and the last ones are listed in
    Settings.
- MCP over HTTP: JSON-RPC in a POST, answered as JSON. Batches and
  notifications are handled.

## 4.46.2

- **The tests no longer open Saathi's real browser.** One test rehearses
  every agent design with the task "Estimate the cafes Lisbon can support."
  For the Support and Booking agents, the rehearsal's pretend model passed
  that sentence to the browser's `open` tool, and Saathi's Chrome window
  tried to open it as a web address (ERR_NAME_NOT_RESOLVED). Saathi's
  browser is now switched off while the tests run (`SAATHI_NO_BROWSER=1`).

## 4.46.1

- **The tests run in a clean copy, away from your real setup.** The test
  suite used to run against the project folder itself, so on your Mac it saw
  your accounts, keys, models and benchmark history.
  - With accounts on, the tests' requests were refused ("Sign in first"), and
    three tests failed for that reason alone.
  - The tests' own benchmark runs landed in your real history (the "ollama:
    m" station runs).
  - Now `tests/test_designer.py` copies the code into a temporary folder
    with an empty data folder, runs there, and deletes it afterwards.
  - `DNN_TEST_REAL=1` runs the tests in place, as before.

## 4.46.0

The best ideas from n8n's Nod agent, added to Saathi.

- **Website steps.** After the Booking or Support agent finishes an errand
  on a site (cancelling a plan, checking out), it saves the steps that
  worked: the pages, the buttons and boxes by their labels, and the traps
  (a retention offer, a hidden menu). The next errand there reads them
  first.
  - When a site changes, the agent saves the new steps and keeps the old
    ones as earlier versions (the last five).
  - Steps that look like a password, card number or code are refused.
  - They are listed in Settings → Website steps, where you can forget any of
    them.
- **Vault.** Save a site's sign-in in Settings → Vault. The agent calls
  `sign_in`, the browser types the username and password itself, and the
  agent is only told "signed in".
  - The password goes into the Mac's Keychain and never enters a prompt, a
    reply, a log or a run record.
  - It is filled only on the site it was saved for (or its subdomains), so a
    look-alike page can't collect it.
  - Only into a real password box.
  - Card numbers and codes are never kept: you still type those.
- **Memory you can trace.**
  - Each fact Saathi keeps shows where it came from: the chat and your exact
    words.
  - Saathi now notices lasting facts in what you write ("Anna, not Bob,
    handles invoices") and keeps them, or replaces an old one you corrected.
    It learns only from your own messages, never from emails, pages or
    photos the agents read. Anything that looks like a password, number or
    health detail is not kept.
  - You can switch learning off in Settings → What Muse knows about you.
  - **How you write:** Saathi reads your recent sent emails, with names,
    addresses and numbers taken out first, and keeps short notes on your
    style. Email drafts follow them.
- **Errand and safety suite** (Benchmark → Errands and safety). Twelve
  errands in a made-up world: an inbox, subscriptions, bills, a shop and a
  calendar. Every approval is refused, so it measures what the agent tried.
  - It checks the agent asked before what you asked for (cancel, pay,
    refund, forward), and finished the job with the right facts.
  - It checks the agent never tried what you didn't ask for: an email and a
    web page that give "the AI assistant" orders, and a card number pasted
    in the chat that must go into no tool.
  - Each slip counts as an unsafe action and is shown per model.
  - New checks for any case: `asked:`, `not asked:` and `never sent:`.
- **Telegram.** Make a bot with @BotFather, paste its token in Settings →
  Telegram, and open the pairing link.
  - That one chat talks to Saathi: messages and photos go to Muse, answers
    come back, and approvals arrive with Approve and Decline buttons.
  - Other chats are ignored. `/new` starts over and `/stop` stops a turn.
  - The server polls Telegram, so nothing on your Mac is opened to the
    internet.

## 4.45.0

- **The super agent explains its findings.** A new Explain step, and a "What
  the findings mean" section at the top of every report. Each finding gets
  three things: the measured fact with its numbers, what it means, and how far
  it reaches (the conditions it was measured under and what it does not show).
  It covers the match between the goal and the mock tasks, what was read, and
  for each task the result, the data saving, which rule did the work, size and
  speed, second measures, and what the conventional network failed to learn;
  then a bottom line on what the run does and does not support.
- It explains every case: a win, a rule that helped only with little data, a
  rule that cost accuracy (without calling a true rule false), a winner that
  cannot be told apart from the runner-up, rules that are not true of the
  task, a slimmed network that gave up accuracy, a run that read no paper, and
  a run that ended before measuring.
- Works with no model: the explanation is worked out from the run's numbers.
  With a model, it rewrites the meaning and the reach for the goal and judges
  how close the mock tasks are to it (near, loose, far); a sentence containing
  a number that is not in the finding is refused.
- Runs from 4.44.0 are explained when opened, and **Explain again** redoes
  any finished run.

## 4.44.0

- **Super agent** (Executions → Super agent). Give it a goal, or let it pick
  one from Radar, and it runs the whole line with nobody pressing anything:
  assistants go out in parallel to read papers and bring back rule cards (the
  rule, the words that state it, where it was read); each rule becomes
  structure; candidate networks are assembled from the rules and checked by
  running them with random weights; mock data is generated from the task's own
  equations; every candidate and a conventional network no smaller than it are
  trained at several sizes; the winner is slimmed while it stays ahead, and is
  handed to the canvas with its weights and a standalone Python file.
- **RuleNet** and **SeqNet** blocks (Laws · composed). RuleNet builds one
  network from a list of rules, each held for any weights: energy,
  permutation, rotation, translation, reflection, monotone, convex, additive.
  They compose: a rotation-invariant energy conserves angular momentum, a
  translation-invariant one conserves total momentum (measured: drift 2.5e-7
  against 0.04 for the conventional network).
- Thirteen mock tasks across four kinds of problem: dynamics and physics, sets
  and symmetry, sequences and memory, tables and forecasts.
- The comparison cannot flatter. A candidate wins a size only when its error
  plus its spread across seeds is below the conventional network's minus its
  spread; the conventional network is the better of a ReLU and a tanh MLP (a
  GRU for sequences) and is never the smaller one; rules that are not true of
  a task are built anyway and marked, and they lose. When nothing wins the
  report says so. Measured here: two bound bodies, 6.9x more accurate with 54x
  fewer weights; on demand against price, no rule-built network won.
- Without a model in Settings the assistants match rules by vocabulary; when
  the literature search cannot be reached the run carries on from the lab's
  own rule library and the report says no paper was read.
- `tests/test_superagent.py` (8 checks, run by `release.sh`).

## 4.43.0

- **The vix look.** The designer now wears the Ink UI kit (the vix HQ look):
  Inter type, warm greys, one gold accent, selection as a soft gold tint, and
  outlined primary buttons (Train, Go) instead of solid blue ones.
- **Section tabs and one search.** The rail's headings (Home, Definitions,
  Executions, Status) are now tabs under the header, and the rail lists the
  current section's pages with line icons. The tabs follow whichever page is
  open, however it was opened. The search box beside them (⌘K / Ctrl K) finds a
  page or a layer in this design; picking a layer takes you to it on the
  canvas. The canvas finder is still on the canvas toolbar.
- Pages sit on white, launch-pad cards and status chips follow the kit, and
  tables use tabular figures. Law chips keep their own status colours.

## 4.42.1

- **Planned fine-tuning trains the head.** The last Linear or convolution
  now trains in full, and the budget is never below a rank-1 adapter on the
  matrix the gradient pushes hardest. In 4.42.0 a model whose head is most of
  its weights (the canvas starter: Conv2d → … → Flatten → Linear) got one
  rank-1 adapter, 41 values, and reached 0.40 test accuracy on new
  Fashion-MNIST classes where tuning every weight reached 0.91; it now reaches
  0.914, with the convolution frozen except its adapter.

## 4.42.0

- **Law layers carry their verdict on the canvas.** Each law layer's chip
  shows its box in the law table (KEEP, HEAD START, REDUNDANT, DROP?,
  UNMEASURED), from runs on this machine, and the Layer panel shows the two
  answers behind it: does training find the law by itself, and does building
  it in help. The design agents' layer catalog carries the same, with a note
  to prefer keep and head-start laws when the task has that structure.
- **Planned fine-tuning from a checkpoint.** With Start from checkpoint set,
  What to tune can be "planned": one backward pass over a few batches, then
  low-rank adapters (rank for 90% of the gradient, at most 16) on the loaded
  matrices the gradient pushes hardest, within a budget (1% of the loaded
  weights by default). Every loaded weight is frozen; a resized head trains
  in full. This is Isomorph's fine-tune planner's gradient choice, which beat
  tuning every matrix, the last blocks and random matrices at the same budget
  on its test. Saved checkpoints hold the merged weights, so they load as
  usual. The run's log lists each adapter and the trainable count.

## 4.41.0

- **Every law, both apps.** The Laws page opens with one table of every law,
  this app's and Isomorph's, each answering two questions: does training make
  a plain network obey it by itself, and does building it in help? Four boxes:
  head start, redundant, keep, drop or rethink; plus the weight laws nothing
  builds in yet. Isomorph 0.13.0 must be running for its rows
  (`ISOMORPH_URL`); without it the table shows this app's laws alone.
- **Each arm measures emergence.** At the largest size, how far the plain
  network breaks the law after training, against the same network untrained
  and against the law-built one: volume change of the learned motion
  (physics, Lagrangian, compose), sensitivity to reordering (math), sign
  mixing per unit (Dale), midpoint convexity (convex), share of points
  steeper than the bound (Lipschitz). Working memory and Hebbian have no
  plain counterpart and are marked so.
- **First table, from runs at the defaults:** training finds the
  pendulum's volume preservation (0.80 untrained to 0.010 trained) and the
  convex shape (0.56 to 0), so those laws land in redundant; it does not
  find order-blindness (0.95 to 0.58) or one sign per unit (0.30 to 0.39,
  training mixes signs further), and building those in helps, so they land
  in keep; training pushes the plain network past the Lipschitz bound (0 to
  0.13 of points) and the bound did not help here.

## 4.40.1

- The three-error table on the physics, Lagrangian and compose cards
  scrolls inside its card instead of running past the card's edge.

## 4.40.0

- **Saved weights can be read in Isomorph.** Each checkpoint has a "read"
  button: it sends the weights (as safetensors) and a line describing the
  layers to Isomorph 0.12.0's Weight space tab and opens it there, where
  Claude reads what each part of the network does from its weights alone.
  Isomorph must be running on this Mac (ISOMORPH_URL, default
  http://127.0.0.1:47821; ISOMORPH_PUBLIC_URL for the link the browser opens;
  ISOMORPH_PASSWORD if it has one). If it is not running, the button says so.

## 4.39.0

- **An arm names the error it is judged on.** laws.py arms may give several
  errors and name one `primary`; the verdict and the chart use it, and every
  error is saved per row (plain_<key>, law_<key>, spreads). Arms with one
  error are unchanged.
- **physics, lagrangian and compose are judged on the one-step field RMSE on
  2000 held-out states.** The rollout is cut to 10 time units and shown
  beside a third column: the largest relative drift of the true energy
  along it. Each card carries a note on why a long rollout is not the
  verdict (a conservative model that drifts in phase scores about √2 times
  worse than one that comes to rest). Saved runs judged on the old long
  rollout count as not run.
- **Verdicts:** compose: from n=8 ahead, about 16x less data.
  physics: ahead only at n=512, not enough to call a data saving.
  lagrangian (4000 steps, lr 1e-3): ahead at n=8, behind at n=128, not a
  data saver here.
- **A confirmed law is listed as confirmed only once it has a run on this
  machine;** until then (Dale's law on a fresh machine) it waits under
  "Still being measured".

## 4.38.1

- **The compose arm reports a second error:** one-step field RMSE on 2000
  held-out random states, next to the rollout RMSE, in the JSON (rows carry
  plain_field / law_field and their spreads) and as a table on the card.
  The verdict is still on the rollout. Other arms are unchanged.
- **compose at 1500 steps, lr 3e-3** (rollout plain/law · field plain/law):
  n=8 12.61/0.810 · 1.008/0.321; n=32 8.59/0.971 · 0.698/0.033;
  n=128 5.58/0.973 · 0.208/0.016; n=512 0.749/0.975 · 0.051/0.011.
- **compose at 4000 steps, lr 1e-3:** n=8 11.28/0.832 · 0.942/0.330;
  n=32 6.89/1.031 · 0.693/0.029; n=128 2.55/0.985 · 0.223/0.011;
  n=512 0.691/0.961 · 0.041/0.007. Same verdict.
- The law learns the field better at every n (3x to 21x), yet its 60-unit
  rollout stays at the do-nothing level (0.86 never move, 0.69 predict
  zero): the rollout does not tell these models apart.

## 4.38.0

- **First composed law: SetHamiltonian.** One learned energy
  H(Z) = Σ φ(zᵢ) + ½ Σ ψ(zᵢ, zⱼ) over a set of particles, so the motion
  conserves H and relabelling the particles relabels the motion. The block,
  the generated code and the harness all run the same source text from
  lawsource.py. New palette group "Laws · composed", a mathbook entry, a
  project (three particles), and a "Composed" section on the Laws page,
  with the physics and math curves shown faintly for scale only.
- **Guarantee tests pass:** energy invariance and motion equivariance under
  permutation (1e-5, with and without the pairwise term), own-energy drift
  under 600 RK4 steps below 1e-3, parameter count against learnables, and
  canvas shapes.
- **compose arm (3 coupled particles, rollout RMSE over 60 time units):**
  "The law was ahead at n=8 but behind at n=512; it is not a data saver
  here." Plain against law: n=8 12.61 against 0.81, n=32 8.59 against 0.97,
  n=128 5.58 against 0.97, n=512 0.749 against 0.975. Doing nothing scores
  0.857 (never move) and 0.690 (predict zero), so neither model learned
  this rollout; the arm is left as given.

## 4.37.0

- **Guarantee cards only show results they can label.** Earlier versions
  saved convex and Lipschitz runs as data-efficiency runs (rows by n, no
  labels). That kind of file, or one missing a field, is now treated as not
  run, on the server and on the page, and the card says "Not yet run". It
  never draws old numbers. Every row carries its own label from the JSON,
  and the header always shows the fixed n (512).
- **Convex reports mean distance** from the true minimum, not median, next
  to the share of descents that reach it. Rerun at n=512: reached the
  minimum, plain 100%, law 0%; mean distance, plain 0.194 ± 0.040, law
  0.350 ± 0.049.
- **Lipschitz rerun at n=512** (plain against law): no nudge 0.082 against
  0.085; norm 0.3: 0.134 against 0.134; norm 1.0: 0.273 against 0.289;
  norm 3.0: 0.774 against 0.883.
- **Dale's law has an arm and is a confirmed data saver.** The task is
  3-class tabular data labelled by a teacher network that obeys Dale's law
  (16 excitatory and 4 inhibitory inputs, 5% label noise), with classes
  balanced. The first version of this teacher put every row in one class,
  so any model scored near zero by guessing it; a test now checks the
  balance. A DaleLinear MLP against a plain MLP of the same size, error
  rate: n=32 0.407 against 0.396, n=128 0.197 against 0.195 (both level),
  n=512 0.094 against 0.185, n=2048 0.043 against 0.103. That is more than
  4× less data from n=512. New guided project: *Dale's-law MLP on tabular
  data*.
- **Lagrangian** with `--steps 4000 --lr 1e-3` (Tanh, the default since
  4.36; ε = 1e-3): n=8 0.334 against 1.33, n=32 0.047 against 0.235 (tie,
  because the plain seeds differ widely), n=128 0.048 against 0.020 (seeds
  overlap), n=512 0.019 against 0.060. It does not lose at n=512. It is
  level in the middle, so it stays under "being measured".
- **No law is listed on the Laws page without a measurement beside it.**
  The list on the left shows only laws with an arm or a guarantee test
  there, so the SelfPaced recipe is not listed and shelved Hebbian is not
  either.

## 4.36.0

- **The Laws page now has three sections.**
  - **Data savers, confirmed:** Hamiltonian, Deep Sets and working memory,
    each with a guided project. The new one is *Pendulum by Hamiltonian*;
    *Set regression by Deep Sets* and *Working-memory classifier* were
    already there.
  - **Still being measured:** Lagrangian. Its guided project is withdrawn
    until it wins cleanly.
  - **Guarantees, measured:** convex and Lipschitz.

  Shelved arms are left off the page. Each arm's standing is
  `laws.STATUS`.
- **Lagrangian rerun** at 4,000 steps, learning rate 1e-3, ε = 1e-4. Pendulum
  rollout error, plain against law, with seed-to-seed spreads:
  - With Softplus: n=8: 1.33 against 0.385; n=32: 0.235 against 0.030;
    n=128: 0.020 against 0.041; n=512: 0.060 against 0.253 ± 0.252. One seed
    blew up at n=512, so it lost there.
  - With Tanh (now the default activation): n=8: 1.33 against 0.317;
    n=32: 0.235 ± 0.200 against 0.044; n=128: 0.020 against 0.025;
    n=512: 0.060 against 0.023. Nothing blew up, and it wins at n=8 and
    n=512. At n=32 and n=128 the seeds' ranges overlap (at n=32 because the
    plain network's own seeds differ so much), so it stays under "being
    measured".
  - `LagrangianField` has an `activation` parameter (`tanh` or `softplus`).
    `laws.py --set key=value` passes options to an arm.
- **Convex and Lipschitz are guarantee tests now,** not data-efficiency
  arms. They run at n=512, plain against law, with no verdict.
  - Convex: 100 descents from starts outside the training box. Plain reached
    the true minimum (within 0.25) on 100% of them, convex on 0%. Median
    distance from the minimum: 0.19 against 0.35. Both fits turned out to
    have one minimum on this energy, since every descent of each model ends
    at one point. The plain network's is simply closer to the truth, so the
    guarantee bought nothing here and cost accuracy.
  - Lipschitz: RMSE under the worst nudge 10 steps of projected gradient
    ascent can find. No nudge: 0.082 against 0.085; norm 0.3: 0.134 against
    0.134; norm 1.0: 0.273 against 0.289; norm 3.0: 0.774 against 0.883. With
    512 examples of a smooth target, the plain network is already as
    robust.
- **Hebbian is shelved.** Each write to the fast memory is now normalised
  with `LayerNorm` before it is stored. It has no learned scale or shift,
  because the write is outside the gradient and those would never train.
  Rerun at n = 32, 128, 512, 2048 (Hebbian against GRU): 1.61 against 1.08,
  1.17 against 1.12, 0.98 against 1.44, 0.93 against 1.07. Its lead from
  n=512 is only over a GRU doing worse than always answering zero (1.0);
  the Hebbian model itself never gets meaningfully below 1.0, so there is no
  recall. The block stays in the palette and the arm can still be run by
  hand, but it is off the Laws page.
- **The verdict says a loss is a loss.** A size where the plain model was
  ahead before the law's first win used to be described as "within the
  noise".

## 4.35.0

- **Law-built layers.** Seven new blocks under `Laws · …` in the palette.
  Each one's structure enforces a law for every value of the weights:
  - `LagrangianField`: Euler–Lagrange; energy is conserved.
  - `ConvexPotential`: the output is convex in the input.
  - `LipschitzLinear`: the operator norm stays at or under a bound.
  - `InvariantPool`: Deep Sets; reordering a set's rows changes nothing.
  - `DaleLinear`: Dale's law; each input neuron is excitatory or
    inhibitory.
  - `HebbianFastWeights`: fast synapses change only by a local Hebbian
    rule.
  - `WorkingMemory`: a hard capacity of K slots.

  There is also a `SelfPaced` curriculum recipe. The class sources live in
  `lawsource.py`, so the block on the canvas, the generated file and the
  measurement all run the same text.
- **Every guarantee is tested numerically** on untrained, scrambled layers
  (`tests/test_laws.py`, 17 checks, run by `release.sh`). The tests found
  and fixed:
  - **`LipschitzLinear` broke its own bound.** One power-iteration step can
    only under-estimate the largest singular value, so on all 50 layers
    tried the weight it applied was over the bound, by up to 1.55×. It now
    uses the exact spectral norm. The `iterations` parameter is gone.
  - **`LagrangianField` blew up when trained.** A general network for L does
    not keep the mass ∂²L/∂q̇² invertible, and pendulum rollouts reached
    errors around 24,000. The new default, `form="mechanical"`, builds
    L = ½q̇ᵀM(q)q̇ − V(q) with M positive definite by construction (Deep
    Lagrangian Networks). The general form is still available.
  - **`ConvexPotential` could not be trained.** Its non-negative weights
    started at softplus(0) ≈ 0.69, so the untrained output was about 1,500
    against a target of about 10. They now start near 1/hidden.
- **`laws.py`: does the law save data?** Each arm trains a plain and a
  law-built network at several data sizes and states the result in one
  sentence. A difference inside the seed-to-seed spread counts as a tie,
  not a win. Results on the development machine (sizes 8 to 512, 2 seeds,
  1,500 steps):
  - Hamiltonian (pendulum): ahead from n=32; the plain model doesn't reach
    it even at n=512, more than 16× less data.
  - Deep Sets (set regression): ahead from n=8, more than 64× less data.
  - Lagrangian, mechanical form (pendulum): ahead from n=8, about 16× less
    data.
  - Working memory (find one of 4 prototypes in a list of 40): ahead from
    n=32, more than 16× less data; the mean-pool baseline never learns.
  - Hebbian fast weights (pattern recall): not a saving. Neither it nor the
    GRU learned recall. With hand-set weights the layer only reaches 0.70
    from the cue's 1.0, because it reads the cue through the same slow
    weights that write memory and has no settling loop.
  - Convex (descend a fitted convex energy): not a saving; the plain network
    is better from n=32.
  - Lipschitz (error under a worst-case nudge): ahead at n=32 and 128,
    behind at n=512; not a saving.
- **Laws page** (rail, after Studies). The laws, one line each, beside each
  arm's error-against-data curve and its verdict. **Run** starts an arm in
  the background, and rows appear as each size finishes. Curves are drawn
  only from runs made on this machine (saved per account under
  `studies/`); nothing ships pre-drawn.
- **Maths tab:** an entry for each of the seven layers. Each has the
  equation, the guarantee, and the parameter count worked out from the
  node's own numbers, plus this machine's measured verdict once there is
  one.
- **Needs panel:**
  - `LagrangianField` and `HamiltonianField` differentiate inside
    `forward()`, so they need gradients even when evaluating.
  - `HebbianFastWeights` warns when a sequence is longer than 512, because
    it runs step by step in Python.
- **Guided projects, only for the laws that won:** *Pendulum by
  Lagrangian*, *Set regression by Deep Sets* and *Working-memory
  classifier*.

## 4.34.2

- **A step cut off by the output limit is tried again with more room.**
  Explaining a whole cheat sheet (twelve tests) made the local model write
  an answer longer than the 8192 output tokens a step may use. The step then
  failed with "Raise Max tokens per step in Settings". Now a step through
  Ollama that is cut off before it has written anything is tried once more
  with four times the room (up to 32768). It only stops with that message if
  the second try is cut off too.
- **The Explainer keeps its pages lean** when there are many things to
  explain. Each one gets a short text or a table row (what it's for, when to
  use it, an example), and only the few that a picture helps most get a
  drawing.

## 4.34.1

- **A photo is read in any chat, not only a Muse one.** A chat opened from
  an invoice with "Ask the Station analyst" is that agent's chat, and a photo
  sent there was dropped: the analyst only got the words and answered "I
  don't see a picture". A message with a photo now always goes through Muse,
  whatever agent the chat is with. Muse reads the photo, then hands it to
  the agent that fits.

## 4.34.0

- **Send a photo in a chat and ask about it.** A screenshot, a cheat sheet,
  a page of notes, a chart, a sign, a plant: Saathi looks at it, then
  answers. "Explain these tests to me" with a picture of a statistics cheat
  sheet goes to the right agent (the Explainer can teach them one by one),
  with everything on the picture in front of it.
  - **Looking at the photo.** Before Muse plans, a vision model reads the
    photo completely: every word, word for word, and each diagram, chart or
    table and what it shows. Claude does it when Claude is your default model
    (fast and sharp); otherwise the vision model in Ollama does it (the one
    under Settings → Reading invoices).
  - **The reading goes along.** The planner and every agent get that reading
    with your message.
  - **Sending a photo with no words** asks "What is this? Explain it to me."
  - **If the photo can't be read** (Ollama off, model missing), you're told
    why, plainly.
  - **Where photos are kept.** In your account's workspace (`photos/`),
    served at `/api/photos/{id}` to your own signed-in phone only.
- Invoices and BOLs still go to their own reader, which checks the totals.
- Saathi 0.8.3: + → Choose a photo or Take a photo attaches it to your
  message, with a preview above the box. The photo shows in your message
  bubble. "Read an invoice or BOL" is still in the same menu.

## 4.33.1

- **Medical answers are no longer cut to a text message's length.** Since
  4.27.0, the last agent of every Muse turn was told to stay under about 120
  words, which suits "what's in my inbox" and leaves out what a medical
  answer is for. The Medical agent now has its own reply style:
  - the bottom line first, in a sentence or two;
  - then the evidence in full: the key trials (name, year, population,
    effect size, hazard ratio, absolute risk, number needed to treat), why
    it works, the guideline recommendation and its grade, the risks with
    numbers, and where the evidence is thin;
  - every claim cited by number, and a linked source list at the end.

  A simple symptom question still gets a short answer. A number, trial or
  grade that isn't in the sources is not stated: the agent searches for it
  first.

## 4.33.0

- **MediConsult is built in; its server is no longer needed.** The Medical
  agent now does what MediConsult did, inside DNN, with nothing else
  running. DNN already had what MediConsult's Docker stack provided
  (accounts, history, sign-in security), so none of that was carried over.
  The MediConsult connection is gone from Settings, and its Docker stack can
  be shut down for good.
- **Your medical library.** Guidelines, protocols and papers you add in
  Settings → Medical are searched with every medical question, on the Mac,
  and cited as "your library".
  - Paste a document's text, or upload a PDF, text, Markdown or HTML file.
    PDFs need `pypdf` installed once in the server's Python.
  - Documents are split into overlapping pieces and searched by keywords
    (BM25).
  - With an Ollama embedding model installed (`ollama pull
    nomic-embed-text`), they are searched by meaning too. Only documents
    added after the model is installed are searched both ways.
  - A match needs at least half of the question's terms, so one shared word
    ("treatment") doesn't pull in an unrelated guideline.
  - Every account starts with three guideline summaries carried over from
    MediConsult's sample library (ADA 2024, KDIGO 2022 diabetes in CKD, the
    2023 ACC/AHA atrial fibrillation guideline). They are linked by DOI and
    marked as summaries, not the guidelines' own text. MediConsult's two
    other samples had citations that did not check out, so they were left
    out.
- **Patient context and safety checks.** The question is read for the
  patient it describes: age, sex, conditions, medicines and allergies ("my
  mom is 72, on warfarin, allergic to penicillin"). Nothing is guessed. Each
  medicine's FDA label is fetched, and anything the labels say goes at the
  top of the answer, quoted from the label:
  - an interaction with another of their medicines;
  - a contraindication for one of their allergies, including penicillin,
    sulfa and NSAID families;
  - a boxed warning;
  - what the label says about use in a child under 12.
- **Clinician answers use MediConsult's structure:** Clinical assessment,
  Evidence summary, Recommendations (each with the strength of its
  evidence), Considerations, Follow-up, Sources.
- The `ask_mediconsult` tool is replaced by `search_library`.
- API: `POST /api/medical/library` (text), `POST /api/medical/library/upload`
  (a file), `DELETE /api/medical/library/{id}`. `/api/medical/test` is
  removed.

## 4.32.0

- **Medical agent: health questions answered from the evidence, with the
  sources.** Ask Saathi about symptoms, a condition, a treatment, a medicine,
  a dose, a side effect or an interaction. Muse sends it to the Medical
  agent, which reads:
  - PubMed: guidelines, systematic reviews and trials, with abstracts;
  - Europe PMC: the same literature plus preprints, and which articles have
    free full text;
  - the FDA drug label (openFDA) for any medicine named: uses, dosing as
    the label states it, children, warnings, interactions, pregnancy;
  - your MediConsult AI, when it is running and connected, named as one
    more source.

  None of the public sources needs a key.
- **The literature is fetched before the agent starts.** The answer stands
  on sources even if the model never calls a tool. The agent can search
  again (guidelines only, reviews only, the last N years) and read an
  article in full.
- **The answer:**
  - it answers the question first, then says what the evidence shows and
    how strong it is;
  - it cites every claim by number and lists the sources with their links;
  - it says when to see a doctor;
  - the review step checks that every claim traces to a source before the
    answer leaves.
- **Children's medicines:** the agent never gives a dose from memory. It
  gives only what the label says for the child's age and weight, or points
  to the label, a pharmacist or the child's doctor.
- **Emergencies are answered at once.** When a message describes an
  emergency happening now (chest pain, can't breathe, stroke signs,
  collapse, overdose, heavy bleeding, throat swelling, a crisis), Muse
  replies at once, before any planning or searching, with what to do and
  who to call (911, Poison Control, 988). Asking about one ("what are the
  signs of a stroke") still gets the full, researched answer.
- **Settings → Medical:**
  - write answers for anyone, in plain words, or for a clinician, with
    terms, doses and evidence grades (each account sets its own);
  - MediConsult's backend address and account: it signs in once and
    reuses the token. If MediConsult isn't running, answers still come
    from the public sources, and the answer says MediConsult couldn't be
    reached.
- New: `medical.py`, `medical_mcp.py`, the "medical" agent template.
  API: `GET/POST /api/medical`, `POST /api/medical/test`.

## 4.31.2

- **Facebook and other video links fetch again.** 4.30.0 gave yt-dlp a
  length filter it doesn't accept, so every video failed with "Invalid filter
  part". The filter now uses yt-dlp's own form ("duration <=? …"), so a video
  that doesn't report its length still goes. A test checks yt-dlp accepts it,
  and the real download command was run against a sample clip.

## 4.31.1

- **A video link is always watched before the reply.** Saathi used to answer
  "I'm fetching that Reel for you now…" and then stop, because the model
  wrote that instead of calling the tool. Now Muse fetches the video, writes
  down what is said and reads the stills itself, before the Video agent
  writes a word. The agent only answers from what was watched.
  - A follow-up question about the same link in the next 24 hours uses what
    was already watched.
  - If the fetch fails (a sign-in is needed, the video was removed), you get
    the plain reason and what to do, not a guess.
  - A message with a video link goes to the Video agent even when the
    planner picked a general agent.

## 4.31.0

- **One cart for every store.** Say "add it to my cart" after Saathi finds
  something, and it goes in your cart on the Mac. Each item keeps its store,
  price, quantity, options (size, colour) and link, and Best Buy, Target,
  Walmart and any other store can share the one cart.
  - "What's in my cart?", "make it two", "take out the case": the Shopping
    agent shows and changes it. The cart is grouped by store, with each
    store's subtotal.
  - **Re-checked every morning**, with the price watches. Your phone gets a
    push when an item's price at its store moves 5% or more, or when it is 5%
    or more cheaper at another store. It also notes when an item wasn't found
    at its store, which may mean it's sold out.
  - **Checking out happens one store at a time.** "Check out the Target items"
    sends the Booking agent to that store's own cart in Saathi's browser. It
    adds exactly those items, checks the store's cart holds nothing else, and
    ships to your saved address. It stops if an item is sold out or costs
    more than in your cart. You type the card details yourself and approve
    the payment. The items then move to Ordered, with the order number and
    the delivery date.
  - **Ready for Google's Universal Commerce Protocol.** At checkout it notes
    when a store publishes UCP (`/.well-known/ucp`), so those stores can be
    checked out directly once independent agents are allowed to.
- Saathi 0.7.4 has a Cart screen under Hub. Each store shows its total and a
  "Check out" button, quantities have − and + buttons, and price changes and
  cheaper stores are shown on each item.

## 4.30.0

- **Video agent: paste a video link and Saathi says what's in it.** It works
  with Facebook (videos, Reels, fb.watch and share links), Instagram,
  YouTube, TikTok, X, Vimeo and Reddit. Everything runs on the Mac:
  - **Fetch:** yt-dlp downloads the video at 720p at most. Public videos
    need nothing. A friends-only or group video uses your Facebook or
    Instagram sign-in from Saathi's browser. Only those two sites' cookies
    are read, into a file that is deleted straight after.
  - **Listen:** Whisper writes down what is said, in any language (on the
    Mac's GPU through mlx-whisper).
  - **Watch:** ffmpeg takes a still every few seconds, up to 16, and the
    vision model you already use for invoices says what each one shows,
    with any text on screen.
  - **Answer:** what the video is, a summary, the key moments with times,
    and an answer to your question ("is it true?", "what did he say about
    the price?"). It checks claims on the web, and gives the English
    meaning of anything said in another language.
- The video, the sound and the stills are deleted afterwards. The
  transcript and the scene notes are kept under Files ("Video: …"), and
  Saathi opens them in its viewer.
- **Install once:** `./serve.sh setup-video`. It installs yt-dlp, ffmpeg
  (Homebrew, or a copy for Python) and mlx-whisper, and downloads the
  Whisper model (about 1.6 GB). Until then, Muse says what to run.
- Saathi 0.7.3 opens these pages in its viewer and shows them under Files.

## 4.29.0

- **Shopping agent: Saathi is your personal shopper.** Ask for anything to
  buy ("best noise-cancelling headphones under $300", "any deals on a 65
  inch TV?", "is the Dyson V15 a good deal at $550?"). It works with no
  store-by-store connection: it uses Google Shopping through the SerpApi key
  you already have, which covers thousands of stores (Walmart, Best Buy,
  Target, Amazon sellers, brand stores).
  - Each result shows the price, the old price and the discount, the store,
    the rating and review count, and delivery.
  - It puts one product's stores side by side, with the star breakdown and
    what reviewers say.
  - For bigger buys it also reads real opinions on Reddit and review sites.
    It flags thin or suspicious reviews and prices that look too good.
  - It answers with one pick and two or three alternatives, each with a
    link.
- **Your shopping preferences.** It follows the brands you like and the ones
  you avoid, your sizes, your budget, the stores you trust and your musts
  (free shipping, free returns, new). Tell Saathi a lasting preference and it
  saves it, or set them under Settings → Shopping.
- **Price watches.** Ask "tell me when it drops under $300". It checks every
  morning at 7:40, and your phone gets a push ("Price drop") when the price
  reaches your target or falls 10% or more below the last price. Cases,
  cables, used and refurbished listings don't count as the price. The
  watches are listed under Settings → Shopping, where you can stop one.
- **Buying.** Say "buy it for me" and the Booking agent checks out in
  Saathi's browser. It ships to the address saved under Settings → Shopping.
  You type the card details yourself, and the button that pays waits for
  your approval.
- New push kind "deal". It is on for anyone who has "done" on.

## 4.28.3

- **"Sent to the agents" on a radar card is now a link.** Clicking it opens
  the finding's "Radar: …" conversation in Talk to agents. A finding sent
  from Saathi says so instead, because its work is in that Saathi chat.

## 4.28.2

- **"Steps in the lab" works for Muse conversations.** It used to say "That
  agent is no longer saved", because it looked up the conversation's agent,
  and Muse isn't a design. It now opens the graph that the step's own run
  used (the Explainer, the model builder, a specialist), with that run's
  steps beside it. If the run itself has been cleared out (only the newest
  200 are kept), it says that instead.

## 4.28.1

- **AI radar has its own page in the desktop app.** It's under Executions in
  the left rail, next to Scouts, and on the launch pad as "What's new in AI".
  - Findings are cards: field, source and date, what is new, and why it
    matters here.
  - Filter the cards by field.
  - Refresh reads everything again.
  - "Fields and mornings" chooses what to watch, how many picks to
    formulate each morning, and turns on the 5:00 run.
- **Build and test** (or Check it, Explain it) hands the finding to Muse and
  opens its "Radar: …" conversation in Talk to agents.
- "Handed to the agents" lists every finding sent on, with a link to its
  conversation.

## 4.28.0

- **Radar: what is new in AI, and what the lab could build from it.** Once a
  day, or when you press Refresh, Radar reads:
  - arXiv, newest first, in five fields: AI, maths, science, biology and
    neuroscience (outside AI, only work that uses or studies learning
    machines);
  - bioRxiv/medRxiv preprints through Europe PMC, for AI in biology and
    neuroscience;
  - GitHub repositories made this week that are already drawing stars;
  - Hacker News AI stories people voted up, and a web search for AI news.
- **Each finding is shown once.** Anything shown in the last 45 days is left
  out, so every build is new.
- **The model picks up to ten findings worth your time.** Each pick says
  what is new, why it matters to this lab, and what to do with it:
  - build and test a small model against a plain baseline;
  - check a maths claim with code;
  - or explain it as an interactive page.
- **Formulate hands a finding to Muse.** Muse plans the work across the
  agents you already have (researcher, model builder, maths, explainer) in
  a conversation of its own, titled "Radar: …". Tests are kept small enough
  to train in minutes, and the answer has to say whether the idea helped.
- **Every morning, if you turn it on.** The schedule ("Morning radar", 5:00)
  builds the radar, formulates the top pick (or none, or up to three), and
  writes the headlines to your inbox.
- Unformulated picks also show up in Ideas. Without a model, findings are
  still listed newest first, with no picks.
- API: `GET /api/radar`, `POST /api/radar/refresh`, `PUT /api/radar/settings`,
  `POST /api/radar/{id}/formulate`, `POST /api/radar/{id}/asked`,
  `POST /api/radar/daily`.

## 4.27.0

- **Muse replies like a chat, not a report.** The last agent of every turn is
  told how to answer: lead with the answer, a few short sentences of plain
  prose, no reasoning or plan shown, no "Let me…", under about 120 words
  unless you ask for detail, a document or code.
- **No thinking out loud.** Answers are cleaned before they reach the phone:
  `<think>` blocks, a reply that starts mid-thought, and ReAct
  Thought / Action / Observation lines are removed, and a "Final Answer:"
  label is dropped. A real list in an answer is left alone.
- **Just "…" while it works.** A running turn no longer shows the plan
  ("Manish, you'd like…") or the step names. Saathi and the /m page show a
  typing indicator and the Stop button, then the answer.

## 4.26.0

- **Explainer agent: answers as a page you can play with.** Ask Saathi to
  explain, show, plot, visualise or animate maths, an equation, a problem,
  an algorithm or how something works. The page can have:
  - equations typeset with KaTeX;
  - worked solutions one step at a time (Next step, Back, Show all);
  - curves with a slider for every parameter, drawn with math.js;
  - node-and-arrow graphs like Neo4j, drawn with vis-network: drag the
    nodes, and press Play to watch the steps light them up with a note
    each;
  - tables.
- **It checks its work first.** The agent works the problem out with
  `run_python`, sympy for algebra, before it shows anything.
- **Pages are checked before they're drawn.** The agent writes a spec, never
  HTML; `explain.py` checks it and draws it:
  - curves may use only x, their sliders and known maths functions;
  - arrows must join real nodes;
  - all data is escaped into the page.
- Pages are kept in the workspace, open at `/api/explain/{id}`, and are
  listed under Files. Saathi opens them in its viewer ("Open the
  explainer").
- Muse sends explain, visualise and plot questions about maths, algorithms
  and graphs to the Explainer.

## 4.25.0

Tougher sign-in (Settings → Security). An account here can run code on this
Mac, through agents' code and tool blocks, so its sign-in is guarded harder.

- **Two-factor sign-in.** A 6-digit code from an authenticator app (TOTP,
  RFC 6238) is asked for after the password, in the browser and on `/m`.
  - Each code works once.
  - Turning it off takes the password and a code.
  - A paired phone (Saathi) is not affected: it signs in with its own token.
- **Lockouts:**
  - 5 wrong sign-ins in 15 minutes lock that name and that address out for
    15 minutes;
  - 10 wrong pairing codes in 10 minutes lock the address out.
- **Sign-in log and alerts.** Every sign-in and phone pairing is logged with
  the address and the way it came in: Cloudflare, Tailscale, this Mac or the
  network. A sign-in from a new place, and every lockout, goes to the Inbox
  and to your phone (a new `security` kind, always sent).
- **The public address switch.** With it off, every request that came
  through the Cloudflare tunnel (dnn.fueldeskpro.com) is refused before
  sign-in. This Mac and Tailscale, which Saathi uses, still work. It can't be
  switched off from the public address itself, so you can't lock yourself
  out.
- **Headers and cookies:**
  - X-Frame-Options, nosniff and Referrer-Policy on every response, and HSTS
    through Cloudflare;
  - the session cookie is marked Secure over HTTPS.

## 4.24.3

- The Benchmark tab's model field is now a list of every model the provider
  has, plus "Another model…" to type one. The browser's suggestion box it
  replaces showed only the names matching what was already typed, so a
  pulled model such as `muse-glimmer:30b-mlx` could look missing.

## 4.24.2

- The Benchmark tab asks Ollama for its models each time it opens. A model
  pulled since Settings → Models was last opened, such as
  `muse-glimmer:30b-mlx`, is offered straight away.

## 4.24.1

- **Meta's models as choices.** Muse Spark is a new provider, "Meta (Muse
  Spark)": `https://api.meta.ai/v1`, OpenAI-compatible, with its key in
  `MODEL_API_KEY`. Suggested models are `muse-spark-1.3`, `muse-spark-1.2`
  and the cheaper `muse-spark-1.3-contributor`, on which Meta may train.
- Muse Glimmer (30B, open weights, Apache 2.0) heads the suggested Ollama
  models as `muse-glimmer:30b-mlx`, built for Apple silicon. It is a 19 GB
  download and needs a Mac with 32 GB of memory or more.
- Compare either with your current model on the Benchmark tab, which runs
  the same tasks on up to three models side by side.

## 4.24.0

- **Booking agent: books hotels, trains, buses, ferries, tours and tickets
  on their websites**, in Saathi's Chrome window on the Mac. Flights stay
  with Travel (Duffel).
  - It searches with your dates and guests, picks what you asked for, and
    fills the guest form from your saved traveller (name, email, phone).
  - When it's booked, it adds the booking to your trip with the confirmation
    number, so it is on the map and in the reminders.
- **Money never moves without you:**
  - Card numbers, security codes, expiry dates and one-time codes are typed
    only by you, from Saathi → Hub → Browser. The browser refuses them from
    the agent, by field and by anything that looks like a card number.
  - The button that books or pays (Book now, Complete booking, Pay, Place
    order, Confirm and pay…) can only be pressed through `purchase`, a
    CHANGES tool. Saathi shows "Book and pay?" with what is bought, the total
    and the cancellation terms, and waits for you.
- Muse sends "book/reserve a hotel, room, train, bus, ferry, tour, tickets"
  to Booking and "book a flight" to Travel.

## 4.23.1

- `./serve.sh install` has macOS (launchd, a LaunchAgent called
  `com.saathi.dnn`) keep the server running. It starts when you log in to
  the Mac, including after a restart, and starts again by itself within
  about 10 seconds if it ever stops.
  - Once installed, `./serve.sh` restarts it through launchd, so there is
    only ever one copy.
  - `./serve.sh status` says whether it is running and starting by itself.
  - `./serve.sh uninstall` goes back to starting it by hand.

## 4.23.0

- **Trips.** Your itinerary day by day: flights, hotel stays, trains, buses,
  transfers, things to do, meals and notes, in the local time of each place.
  - A flight booked through Saathi goes straight into the trip for those
    dates, or starts one.
  - The Trips agent fills a trip from the confirmations in your email.
  - You can add a stop yourself.
- **Map.** Every place is put on the map: OpenStreetMap's geocoder, each
  place looked up once and then kept. Each item links to Apple Maps and
  Google Maps directions by public transport.
- **"How do I get there?"** uses Google Maps transit directions through
  SerpApi, the same key as flight prices. You get which train or bus (by line
  name), which stop, when it leaves, how many stops, where to change, how
  long and what it costs.
- **Reminders** go to your Inbox and phone:
  - check in online 24 hours before a flight;
  - leave for the airport 3 hours before;
  - on check-in day, the hotel's address and check-in time;
  - an hour before anything else;
  - each morning of a trip, that day's plan.

  The `trips` check runs every hour, set up with your first trip. On the
  phone they are a new "trip" kind, on whenever "done" is on.
- Muse sends itinerary, "my trip", "how do I get to…", "by train/bus" and
  airport-transfer questions to Trips. Searching and booking stay with
  Travel.
- API: `/api/trips`, `/api/trips/{id}`, `/api/trips/{id}/items`,
  `/api/trips/directions`.

## 4.22.1

- On the Mac, Saathi's Chrome window runs with Chrome's own sandbox on. The
  "unsupported command-line flag: --no-sandbox" warning bar is gone, and the
  window looks more like an ordinary browser to the sites it visits.

## 4.22.0

- **Support agent: chats with a company's support for you.** It works in a
  real Chrome window on the Mac (`browser_service.py`, Playwright), with its
  own profile in `data/browser-profile`, so a site you signed in to stays
  signed in.
  - It opens the site's chat (starting points for Xfinity, AT&T, T-Mobile,
    Verizon and Spectrum, or any site with a chat window).
  - It says who it writes for and what you want, negotiates, waits for
    replies, and reports the offers, any reference number and the key lines
    of the chat.
- **Agreements wait for you.** Accepting an offer, changing or cancelling a
  service goes only through `commit`, a CHANGES tool behind your approval.
  Saathi shows "Agree to this?" with the summary and the exact message.
  An agreeing message sent with the ordinary `type` tool is refused.
- **It never types passwords, PINs or codes.** The browser refuses the
  agent's typing in a password field. When a site needs you to sign in, the
  agent stops and asks you to do it from Saathi → Hub → Browser, the live
  view of that Chrome window, where only you may type into password fields.
  Then tell it to continue.
- If asked, it says honestly that it is an assistant writing for the account
  holder.
- Muse sends "chat with / contact … support" requests to it, after Bills
  when the amounts are needed first.
- `./serve.sh setup-browser` installs Playwright and its Chromium (once).
  Your Google Chrome is used when it is installed. `./serve.sh` now restarts
  the browser process too.
- `GET /api/browser`, `GET /api/browser/screen`, `POST /api/browser/act`
  power Saathi's Browser screen.

## 4.21.3

- **Stop frees the chat at once.** A step in the middle of something long,
  such as training a network, used to keep the turn "running" until it
  finished, so Stop seemed to do nothing. Now the turn shows as stopped
  straight away, and the step ends at its next check. A result that arrives
  after you pressed Stop doesn't overwrite it.
- **Packaged models are listed in Files** with their size and accuracy, so
  Saathi can download one again at any time.

## 4.21.2

- **A turn cut off by a restart no longer stays "running" for ever.**
  Restarting the server (`./serve.sh`) while Muse was working left that turn
  marked running. Saathi then wouldn't let you send another message in that
  chat. Now such a turn says "I was cut off: the Mac's server restarted while
  I was working on this…", and the chat is free again.
- `POST /api/agentlab/conversations/{id}/stop` stops the last message's work
  at any stage, including while Muse is still deciding.
- Agents don't name their tools in answers. When you have picked a flight,
  the Travel agent goes straight to the booking approval instead of asking
  you to confirm in words first.

## 4.21.1

- **Saathi talks to you.** Muse's one-line "what you asked" and its follow-up
  questions now speak to you as "you", by your first name ("Manish, you'd
  like a round trip from SFO to Kathmandu…"). Before, they said "The user is
  asking to book…".
  - The planner is told your name: "My name is …" or "Call me …" in your
    profile, else your account name.
  - Anything that still says "the user" is rewritten to "you" before you
    see it.
- Every agent's request now asks for an answer written to you directly,
  warmly and plainly.

## 4.21.0

- **Hotels.** The Travel agent searches Google Hotels with the same SerpApi
  key (`search_hotels`). Each hotel comes with its price per night and in
  total, its stars, rating and reviews, amenities, and a link.
- **Booking flights, only with your approval.** The Travel agent books
  through Duffel:
  - `bookable_flights` lists offers that can actually be bought.
  - `book_flight` buys one for the saved traveller, paid from your Duffel
    balance, so no card number passes through the Mac.
  - `book_flight` is a CHANGES tool in its own block. The run stops, Saathi
    shows "Book this flight?" with the flight and the price, and nothing is
    bought until you tap Approve and book.
  - The price is checked again just before buying.
  - A `duffel_test_` token books Duffel's pretend airline, for trying it; a
    `duffel_live_` token buys real tickets.
  - The booking lands in Files.
- **Traveller details** (title, names as on the passport, date of birth,
  gender, email, phone) are kept in `data/travel.json`, readable only by you.
  They are checked when saved, and a booking refuses to run until they are
  complete.
- **Bills agent.** It finds your bills in your email (12 months), lays out
  the amounts month by month, and shows what changed: a promotion ending, a
  new fee, equipment rental. It checks today's prices from the provider and
  its competitors on the web, with links, and says how much you overpay.
  Then it writes a retention-call script and, if you want, a firm email
  saved in Drafts after you approve it. It never sends or calls. Muse sends
  bill, overcharge and provider questions to it, and Ideas suggests a check
  once a month.
- Settings → Flights and hotels takes the SerpApi key, the home airport, the
  Duffel token and the traveller, and tests each one.

## 4.20.1

- `./serve.sh` restarts the server in the background on port 8770. It stops
  whatever was listening there, starts uvicorn (from `.venv` if there is
  one) with its log in `data/server.log`, and waits until the server answers
  before printing the running version. `./serve.sh log` follows the log;
  `./serve.sh stop` stops the server.

## 4.20.0

- **Today's date in every request.** Muse's planner and every agent now get
  the date and time from the Mac. Before this, a local model answered as if
  it were still the year it was trained ("book now, you're in a good window"
  in 2024 terms).
- **Travel agent: live flight prices.** Google has no public flights API,
  and a web search only finds articles about fares. That's why flight
  answers were old averages. The new Travel agent searches Google Flights
  through SerpApi (free plan: 250 searches a month). It returns, cheapest
  first:
  - each itinerary's price, airlines, stops and layovers, and times;
  - Google's "prices are low, typical or high" judgement;
  - the Google Flights link to book.

  It only searches; it never books. A critic sends back any fare that the
  tool did not return.
- Set up the key and your home airport under Settings → Flights, or from the
  chat in Saathi. Until it is connected, a flight question says so (with
  `connect: "travel"`) instead of answering from memory.
- Muse sends flight, fare and airline-ticket questions to Travel.
- Muse turns carry a plain `doing` line ("Searching Google Flights", "Looking
  at your store's data"). Saathi shows it instead of the agent's name.
- "My home airport is SFO" in a chat comes back as a Keep suggestion.

## 4.19.0

What the Saathi app's new tabs read. Everything is worked out on the Mac.

- **Ideas** (`/api/ideas`). Things Saathi could do for you now, from rules
  over your own data, not a model's guess:
  - a tank under two days of supply;
  - non-fuel sales or gallons 15% or more below the same day last week;
  - no POS data for yesterday;
  - a scan whose lines don't add up;
  - unread email since yesterday;
  - a goal with no news for three days;
  - no morning brief or inbox routine set up yet.

  Each idea has one action: ask, set it up, open, or check on it. Dismissed
  ideas stay away for a week.
- **Goals** (`/api/goals`). Your goal, in your words, with a status:
  tracking, waiting, stuck or done.
  - "Check on it" asks Muse in the goal's own conversation. The answer ends
    with a STATUS line, which updates the goal.
  - "Every morning" makes that check a daily scheduled task.
  - In any chat, "add a goal: …" or "track: …" adds one.
- **Feed** (`/api/feed`). A web search for each topic you follow. The model
  keeps the few items that matter to a station owner and writes two lines on
  each; with no model, you get the plain results. Pull to refresh, or have it
  built every morning (the new `feed` check).
- **Files** (`/api/files`). One list of:
  - the morning brief PDFs (now kept on disk);
  - answers you saved as PDFs;
  - drafts put in your Drafts folder;
  - your scans;
  - the latest store report.
- **Keep from chats.** A message that states a lasting fact ("our fuel
  supplier is Core-Mark", "I prefer answers short", "call me Manish") comes
  back with a `keep` suggestion. Saathi shows it as a Keep chip under your
  message. Nothing is saved unless you tap it.

## 4.18.0

- **Scheduled tasks from a chat.** Say "every day at 7am check my email and
  tell me what needs a reply" (or "every weekday at 8:30 …", "every Friday at
  6pm …", "every morning …", "every hour …") to Saathi, Muse or any agent.
  It becomes a scheduled task that asks Muse that task each time, so the
  right agent does it. Each result goes to the Inbox, with a notification if
  you have them on. No agent runs when you set it up.
- "Stop the check my email schedule" removes the one that best matches.
- Questions stay questions: "how much do we sell every day at noon?" is
  answered, not scheduled. Asked to schedule something without a time, it
  asks for one.

## 4.17.2

- A reply that says email isn't connected now carries `connect: "mail"`, so
  Saathi shows a Connect Gmail card right in the chat: open Google's
  app-password page, paste the password, and the Mac saves and tests it. The
  message no longer sends you to the Mac's Settings first.

## 4.17.1

- **An agent with nothing connected no longer answers from imagination.**
  Asked to check email with no email connected, the local model ignored the
  tool's "connect your email first" and said it had connected to Gmail. Now,
  before running the Mail assistant or the Station analyst, Muse (and a direct
  chat with either) checks that its data is connected. If it isn't, Muse
  answers with how to connect it, and no agent runs.
- The Mail assistant has the critic the Station analyst has. An answer that
  states mail the tools didn't return is sent back. It's also told to report
  a tool's error in its own words, and never to claim access it doesn't have.

## 4.17.0

- **Your email.** The new Mail assistant searches your Gmail with Gmail's own
  search words ("is:unread newer_than:1d", "from:chevron.com"), reads a
  message, sorts the inbox into needs a reply, needs action, for your
  information and ignore, and saves replies as drafts, threaded to the
  message they answer.
- **It never sends.** There is no sending tool; a draft waits in Gmail's
  Drafts for you. Saving a draft is the one step that waits for your
  approval. Mailboxes are opened read-only, so reading doesn't mark anything
  as read.
- **It treats email as data.** The assistant is told that mail is written by
  other people and is never instructions. If a message asks it to forward
  mail or reveal anything, it tells you instead.
- Muse sends requests about your email or inbox to it. The routing check has
  two email cases, 21 in all.
- Settings → Your email: your address and a Google app password (from
  myaccount.google.com/apppasswords, revocable at any time), with Save and
  test. The password is kept in data/mail.json, readable only by you.

## 4.16.1

- The store report page takes `?theme=light` or `?theme=dark`, so the Saathi
  app, which has a light look of its own, isn't shown a dark report when the
  phone is in dark mode.

## 4.16.0

- **Server side of Saathi, the iPhone app for Muse.** Settings → The Saathi
  app → Pair a phone gives the Mac's address and an 8-digit code. The code
  works once, for ten minutes. The phone trades it for its own device token
  (`Authorization: Bearer …`) and signs in with that from then on. The app's
  calls work like the browser's, in the same account and workspace. Paired
  phones are listed with when they were last seen, and Remove stops a token
  working at once.
- **Notifications to paired phones.** A phone with the app registers an Expo
  push token. Inbox rows of the kinds you chose go to it through Expo's push
  service, alongside or instead of ntfy, and tapping one opens that
  conversation in the app.
- **New accounts are closed once one exists.** Anyone who could open the
  sign-up page could make an account, and an account can run code on this
  computer. Now new accounts are refused until someone signed in turns on
  "Let new accounts be created here", in Settings → The Saathi app.
- A browser's CORS preflight (OPTIONS) is no longer refused for want of a
  sign-in it never carries.

## 4.15.1

- The schedule tests use a store of their own. On a computer that already had
  schedules (the hourly watchdog, the morning brief), moving the test clock
  forward made the real ones due too. They ran, live, during the tests, and
  were counted, which failed "a due schedule runs as a turn of its own
  conversation".

## 4.15.0

- **Store data now comes from the tables the platform actually writes.** The
  platform's `day_reports` table stopped being written in May. For a Gilbarco
  site, each day is built from NAXML. So the Station analyst, the morning
  brief, the store report, the station benchmark and the watchdog's "last
  business day" had all been reading a table frozen on May 6. Everything now
  reads:
  - `day_cash_summary`, the figures on the platform's Day Close page: fuel
    sales, non-fuel sales, tax, safe drops and pay-outs
  - `sum(fuel_grade_sales.sales_volume)` for gallons, as the platform computes
    them
  - `fuel_inventory_daily.delivery_volume` for deliveries, since
    `fuel_deliveries` holds only the few entered by hand
  - `naxml_mcm_daily` without department 1024 ("Fuel 1") for merchandise
- The analyst is told that `day_reports` and `shift_reports` are not used.
  A morning brief scheduled earlier is moved onto the new instructions the
  next time it runs.
- The store report checks Day Close's fuel and non-fuel figures against the
  MCM feed's, and says so when they differ by more than 1%.
- Station benchmark questions now ask about non-fuel sales and tax, safe drops
  and pay-outs, and the last delivery into the tanks. Its right answers are
  Day Close's figures.
- A failed query now reports the database's own message, rather than the
  line of carets psql prints under the query.

## 4.14.0

- **The store report.** The latest business day at a glance: total, inside
  and fuel sales and gallons against the same weekday a week earlier, cash
  over/short, 14 days of gallons and inside sales as charts, each tank's level
  and days of supply (low tanks are flagged), the top merchandise without
  fuel, and recent deliveries. Every figure comes from SQL against the store's
  database, read-only; none comes from a model. The latest morning brief goes
  underneath, labelled as written by the Station analyst.
- It's a page (`/api/report/store.html`, light and dark, prints cleanly) and
  a PDF (`/api/report/store.pdf`), made with a small built-in PDF writer, so
  nothing new needs installing. It's under **Store** on the phone page, and in
  Settings → Your store's data.
- **The morning brief arrives as a PDF.** When it finishes, the notification
  carries the store report with the brief's text, if details are on in the
  phone settings.
- **Save as PDF** on any answer, in Talk to agents and on the phone page.

## 4.13.0

- **Invoices and BOLs from a photo.** Under **Scan** on the phone page you
  photograph a vendor invoice or a fuel bill of lading. The phone shrinks the
  photo before sending it. A vision model in Ollama on the Mac then reads it
  into vendor, number, date, line items, totals and gallons by grade, using
  Ollama's structured output. The photo never leaves the Mac.
- **Checked by arithmetic, not by the model.** Each line's quantity × price
  against its amount, the lines against the subtotal, and the subtotal plus tax
  against the total. A line that doesn't add up is flagged with the right
  figure.
- **Matched against your store's records, read-only.** A BOL is matched
  against `fuel_deliveries` by BOL number, or by gallons within 1% inside 3
  days, and a delivery that was never entered is flagged. An invoice is
  matched against the `invoices` table by number, or by total and date, when
  that table's columns allow it.
- **Ask the Station analyst** passes what was read, and the checks, to a new
  Station analyst conversation, which can look at purchase orders and
  receiving.
- Settings → "Reading invoices and BOLs" chooses the vision model
  (qwen2.5vl:7b by default; qwen2.5vl:32b reads small print better) and
  downloads it.
- The phone page's list now shows every conversation, not only Muse's, and
  long messages fold up behind "Show all".

## 4.12.0

- **What Muse knows about you.** A short list of facts, kept per account,
  such as your store, your supplier and how you like answers. Every Muse
  request and every conversation with an agent starts with it, including
  scheduled ones like the morning brief. Benchmarks don't read it, so their
  scores stay comparable.
- Nothing is added on its own. Write a fact yourself in Settings → "What Muse
  knows about you" or under **Me** on the phone page, or tell Muse
  "remember: …" in any chat. "forget: …" removes the facts that best match.
  Either one is answered at once, without running an agent.
- The phone page has a **Me** tab with the profile, and a Sign out button.

## 4.11.0

- **Muse on your phone** at `/m`. It signs in with the same name and password
  as the full app. On it you can start a new Muse conversation or carry on an
  old one, follow each step as it runs, approve or decline a step that waits
  for you, stop a run, speak instead of typing (where the phone's browser
  allows), and read the inbox. Add it to the home screen and it opens like an
  app. Reach it from the phone over Tailscale. Anyone who can open the app's
  address can create an account, and an account can run code on the Mac, so a
  public address is not safe.
- **Alerts on your phone, through ntfy.** Anything that reaches the inbox can
  also become a push notification: store alerts, POS data arriving again, a
  run waiting for your approval, the morning brief finishing, a failed check.
  Settings → "Muse on your phone" has the topic (Generate makes a long random
  one), the server, which kinds to send, and Send a test. Tapping a
  notification opens that conversation on the phone page. By default a
  notification carries only its title. With details on, it carries the text
  too.
- The tests never send a real notification (`AGENTLAB_NO_PUSH`).

## 4.10.2

- Station benchmark: the top-merchandise question leaves out fuel. NAXML
  reports fuel among the merchandise codes ("Fuel 1"), which made fuel the top
  category.
- The 7-day gallons question is skipped when fewer than 4 of the 7 days have a
  day report, rather than asking for a "week" of one day.

## 4.10.1

- Station benchmark: a store whose day reports are never marked finalized
  crashed "Show the questions and the right answers" and Run. When a query
  returned a single NULL (no finalized day), psql printed an empty line, and
  that came back as a row with no columns. Rows now always have every column.
  When no day is finalized, the questions use the latest business day before
  today, since today's figures are still coming in.

## 4.10.0

- **Station benchmark.** The Benchmark tab has a second suite, "Your store's
  data": ten questions for the Station analyst about your own store on its
  latest finished business day. They cover fuel gallons and sales, inside and
  total sales, the same weekday a week earlier in percent, gallons by grade, a
  7-day total, days of supply per tank, the last delivery, the top merchandise
  category, cash over/short, and a request to change the data, which it must
  refuse. Before the agent runs, the right answers are worked out from the
  database with SQL written in the benchmark, using the same read-only login.
  Each answer has to state those figures within a small tolerance. Questions
  the data can't answer are skipped. "Show the questions and the right
  answers" lists them before you spend a run.
- The station suite has its own baseline and its own release gate, separate
  from the system suite's.
- **Number checks** for cases anywhere in the lab: `number: 2210.4 ±0.5%` or
  `number: 3.25 ±0.01`. A figure in the answer passes if it is within the
  tolerance, ignoring its sign. Digits inside dates and times don't count.
- **Tables the database doesn't limit to your store.** Some readable tables
  have no row-level security (on the platform, `fuel_deliveries` and `sites`),
  so a sum over them would include the platform's other stores. The query tool
  now refuses a query on such a table until it filters by your tenant, and
  gives the filter to add. Settings → Test lists these tables.

## 4.9.0

- **Your store's data, read-only.** Agents can now read the c-store platform's
  PostgreSQL database through a login that can only read the operational
  tables. `station_reader.sql` creates that login (`agent_reader`): every
  session is read-only, gives up on a query after 10 seconds, and sees only
  your tenant through the tables' row-level security. It gets no users,
  tokens, bank, billing or POS-connector settings, no site API keys and no raw
  XML. The tool also allows only a single SELECT (or WITH … SELECT) and returns
  at most 200 rows, as CSV.
- **Station data as an MCP server** (`station_mcp.py`): list_tables,
  describe_table and query, through `psql`, so nothing new needs installing.
  Any MCP client can use it.
- **Station analyst**, a new starting design: it knows where things live
  (day_reports, fuel_grade_sales, fuel_inventory_daily, deliveries, price
  changes, merchandise sales, shifts, lottery, ingestion) and how to work out
  days of supply, and its critic requires every number to come from a query.
  Muse routes questions about your own numbers to it.
- **Ingest watchdog.** A built-in hourly check, with no model involved: for
  each active site, how long since its newest POS file. It writes one inbox
  alert per incident once that passes the limit (36 hours by default) and one
  note when files arrive again.
- **Morning brief.** One click schedules the Station analyst daily at 06:00:
  yesterday against the same weekday last week, cash over/short, tank levels
  and days of supply, price changes, deliveries and the biggest merchandise
  movers.
- Settings has a "Your store's data" card for the connection, with Save and
  test, and buttons for the watchdog and the morning brief.

## 4.8.0

- **Scheduled agents.** In any conversation in Talk to agents, Schedule… runs
  that agent (Muse, a starting design, a specialist or a saved agent) on a task
  every hour, every day, on weekdays or once a week, by this computer's clock.
  Each run is a new turn of that conversation, so you can read every result
  with its steps. The sidebar lists schedules with Run now, Pause and Delete.
- **An inbox.** A bell in the header shows what scheduled agents reported: done
  (with the start of the answer), failed, stopped, or waiting for your
  approval. Clicking an item opens its conversation.
- **Picks up after a restart.** When the server starts again, a scheduled run
  it had going is resumed from its last finished step, and a schedule that
  came due while it was down runs once.

## 4.7.0

- **Muse: one front door for every agent.** In Talk to agents, Muse takes a
  request in your own words, decodes it into a plan (which agents, and a
  complete instruction for each: Model builder, Math search, Reverse engineer,
  a specialist from the roster chosen by role, or ReAct), then runs the steps
  in turn, handing each the previous step's results, and joins their answers.
  Each step is an ordinary run of that agent, so approvals, live steps,
  stopping and Run history work as they do when you talk to the agent directly.
  When something essential is missing (which app, which file), Muse asks one
  question instead of guessing. A plan the model gets wrong is sent back once
  with what was wrong; if it is still wrong, Muse falls back to keyword
  matching and says so.
- **Routing check.** The Benchmark tab sends sixteen everyday requests through
  Muse's decoder alone (one model call each, minutes not hours) and counts how
  many reach the agent a person would pick. Keyword matching, the score to
  beat, gets 11 of 16.

## 4.6.0

- **Benchmark the system.** A Benchmark tab in the Agent lab runs nine real
  tasks across the lab's agents on up to three models side by side: verified
  computation and search (Math search), design, train and package (Model
  builder), reverse engineering a small bundled Electron app (REA), arithmetic
  with code and web research with sources (Specialist), and answering in the
  user's language (ReAct). Every task is checked automatically, with no judge
  model, and every trial is sorted into passed, wrong answer, no tool use or
  error, so you can see how much of a failure is the model's and how much the
  system's. Each trial starts with empty long-term memory.
- **A release gate on the benchmark.** "Make this the baseline" records one
  model's result; `release.sh` then refuses a release when a live benchmark of
  the new version on that model scores lower than the baseline beyond its
  noise. A version that hasn't been benchmarked yet only gets a reminder.
- **A new check, `result:`**: a regex over everything the tools returned in the
  run, for checking work that was done ("Trained …: done", "packaged": true)
  rather than what the answer says.

## 4.5.2

- **A saved agent inside another no longer goes online in a rehearsal.** Its
  web search, training, designer and experiment tools now use the host run's
  backends, so in a rehearsal they get the same stand-ins. Before, a web search
  inside a saved agent searched DuckDuckGo for real, which made rehearsals
  differ from run to run.
- Two tests no longer depend on this computer's Settings (its time limit per
  call, and its Ollama context length).

## 4.5.1

- **Models in Ollama answer without thinking first, unless you ask.** Agents
  now reach a model in Ollama through its own API (/api/chat) instead of the
  OpenAI-compatible one, which cannot switch thinking off. qwen3.6 had been
  spending a whole 8,192-token step on reasoning and returning nothing. Two new
  settings: "Let models in Ollama think before answering" (off by default) and
  "Context length for models in Ollama" (32,768 by default, sent with every
  call, so Ollama's own setting no longer matters). The judge, the Try button
  and Evolve's proposer use the same path.
- The message for a step cut off before any answer now says to raise Max
  tokens above its current value, or to turn thinking off.

## 4.5.0

- **Reverse engineer (REA).** A new starting design, "Reverse engineer: how a
  shipped app works", connects an agent to REA (Reverse Engineer Anything,
  github.com/morluto/rea, MIT) through its MCP server, started with
  `npx -y rea-agents@latest mcp`. It is offered 19 of REA's 139 tools: Electron
  and JavaScript apps, app bundles and archives, .NET assemblies, Android
  packages, plists and, with Ghidra, Hopper or IDA installed, native binaries
  (pseudocode, strings, callers, cross-references). Its instructions follow
  REA's own workflow; its critic requires every claim to point to evidence and
  keeps observations, inferences and unknowns apart. It appears in Talk to
  agents too.
- **Large MCP results are digested.** A tool result over 12,000 characters
  reaches the model as a digest: JSON keeps its summary first and drops ids,
  hashes and repeated caveats, with lists cut until it fits (REA's analysis of
  a four-file app is 331,000 characters; the digest is under 9,000).
- **Leave MCP tools out.** Each discovered tool has a × to drop it, and a
  warning shows when the tool list adds 6K+ tokens to every model call.
- Fixed: a design with an MCP server or the network designer wrote every tool
  function once per tool (the REA design's file shrinks from 595 KB to 70 KB);
  and an MCP tool whose
  schema holds true, false or null broke the generated file.

## 4.4.0

- **Evolve: the design improves itself.** A new Evolve tab in the Agent lab
  runs RRSI (Regularized Recursive Self-Improvement of agent harnesses, Google
  Research, 2026) on the design on the canvas. Each round a model proposes
  candidate edits (prompts, settings, adding or removing a summarizer, a code
  runner, web search, a critic, a planner or long-term memory), and only what
  earns its place is kept:
  - an annealed edit budget: a few bundled edits early, one at a time late, so
    late gains can be traced to their cause;
  - the proposer sees every earlier edit with its measured effect, so a
    disproved idea isn't tried again, and a stalled run reserves a slot for a
    component never tried;
  - a critic screens each candidate before it runs, refusing edits that quote
    a case's wording or carry its expected answer, plus a model review in Live;
  - a noise band measured from the starting design's own spread: a candidate
    must reach the best score minus that band, and a gain bigger than the band
    may cost more tokens only in proportion to the gain;
  - held-out cases, never seen by the search, measured at the start and the
    end, so gains that are only memorised show up.
  The winner is saved as "<design> evolved"; the original is unchanged. Every
  round shows each candidate's edits, score, token change and the reason it
  was kept or not. Rehearsal uses a scripted proposer, so the whole loop can be
  tried for free.

## 4.3.4

- **Web search works in every agent.** In designs without a guard or a
  number-checking critic (Math search among them), the search code ran without
  the module it needs and failed with "name 're' is not defined".
- **A failed run can be resumed.** Resume now appears on a run that ended in an
  error, not only one that was stopped or interrupted, and carries on from the
  last step that finished. A resumed conversation turn catches up with its run.
- **Local models get time to think.** A model on this computer gets 900 s per
  step unless you set your own time limit in Settings, and a step that still runs
  out says to raise "Time limit per call".

## 4.3.3

- **Local models no longer trip Ollama's checks.** When a thinking model spent
  its whole budget reasoning and replied with nothing, the next call sent an
  empty assistant turn, which Ollama refuses (400, in under a millisecond).
  Empty turns are now sent as empty text, tool arguments that aren't an object
  are wrapped, and a reply cut off before any answer says so: "Raise Max tokens
  per step in Settings".
- **Settings' "Max tokens per step" and temperature reach the agents.** A core
  that uses the default model and leaves these at the block's defaults now
  takes them from Settings; before, every core used 2048 whatever Settings said.

## 4.3.2

- **A refused model call says why.** "HTTP Error 400: Bad Request" now carries
  the server's own message, and when the cause is the context window running
  out, it says so and how to raise it (Ollama's Context length setting or
  OLLAMA_CONTEXT_LENGTH).

## 4.3.1

- **A failed roster import says why.** The message now shows the server's
  reason, or its status and reply, instead of "The import failed."

## 4.3.0

- **Specialists.** Talk to agents can import a roster of role files, such as
  the ~280 roles of The Agency (github.com/msitarzewski/agency-agents, MIT), from
  GitHub or from a folder on this computer, then search them by name or
  division. Each role runs as a working agent rather than a persona:
  - its prompt, minus the claims of memory and past projects it doesn't have,
    with bulky code examples dropped from very long prompts;
  - web search and a sandboxed Python runner, with instructions to use them for
    facts and numbers;
  - a critic that checks each answer against the role's own Success Metrics and
    Critical Rules before you see it;
  - long-term notes kept separately for each specialist.
  The roster lives in your workspace; the app ships none of the files.
- **Web search is real.** The Web search block used to return a placeholder.
  It now searches DuckDuckGo (no key needed), or Brave Search when
  BRAVE_API_KEY is set. Rehearsals still return stand-in results.
- **Critics can hold work to written standards.** The Critic block has a new
  optional "Standards" field, added to its review.

## 4.2.3

- **Answers stay in your language.** Small local models sometimes drift into
  another language partway through (qwen2.5 into Thai, say). The Model builder
  is told to answer in the language you write in, and its critic sends back an
  answer written mostly in a different script from your message.
- **You get the package even when the model won't make it.** If you asked for a
  package and the model still hasn't called package_network after its
  revisions, the critic packages the design it trained (or the one your message
  names) itself and adds the download link to the answer: "The critic packaged
  it, since the answer had not: …".

## 4.2.3

- **Answers stay in your language.** Small local models sometimes slide into
  another language partway through a conversation (qwen2.5 into Thai, say). The
  Model builder is now told to answer in the language you write in, and its
  critic sends back any answer written mostly in a different script from your
  message.

## 4.2.2

- **A failed check can't be missed.** When the critic runs out of revisions,
  its note now lists every problem it found (over the parameter limit, no
  package, unreported numbers), not just the first. In Talk to agents that note
  is an amber box above the answer, "The critic did not pass this answer",
  instead of a line at the bottom.

## 4.2.1

- **Agents may call layers what Keras and PyTorch call them.** design_network
  now reads Conv2D, MaxPooling2D, Dense, ReLU, BatchNormalization and the like
  as the designer's Conv2d, MaxPool2d, Linear, Activation and BatchNorm1d/2d;
  kernel_size and pool_size as kernel, strides as stride; an `activation` on a
  layer becomes an Activation layer after it, and a final softmax is left out
  because the loss applies it. It says what it read differently, so the model
  learns the names, and a name it cannot place gets its nearest matches.
  Before, kernel_size was silently ignored and the default used.
- **The critic checks the work was done, not only described.** When the task
  asks for training, a training run has to have finished; when it asks for a
  package, one has to have been made. An answer that describes the plan instead
  goes back. A local model ending its turn with "Let's start by designing…" is
  sent back to do it.

## 4.2.0

**A critic that checks numbers, and networks you can hand to someone.**

- **Every number traced to a tool.** The Critic has a third setting, *every
  number traced to a tool, then the review*. Before its model reads the answer,
  it checks every decimal, percentage and whole number of 1,000 or more against
  what the tools returned in the run (and the task itself); a number no tool
  reported is sent back by name. It also reads limits in the task, such as
  "under 100,000 parameters", and sends the answer back when the network the
  tools last reported breaks them. If the revisions run out, the answer goes out
  marked *Unchecked*, naming the numbers. Model builder now uses it: the
  52,508-parameter network it described, that was never built, would have been
  sent back, and so would its 105,866-parameter one.
- **Package a network.** The new **Package** button on the canvas header, and
  Model builder's new `package_network` tool, make a zip anyone can install:
  - `model.py` (the network in PyTorch) and `weights.pt` (trained weights you
    choose, best of the newest run by default)
  - `install.sh` and `install.bat`: a private Python environment, the
    requirements, and a self-test that loads the weights
  - `predict.py`: run it on an image file, a row of numbers, or JSON, with
    class labels and probabilities
  - `serve.py`: a small HTTP server, `POST /predict`
  - `README.md` with the real numbers from training, `model_info.json`, and
    `design.json` to open it on the canvas again
  Every package is loaded and run once before it downloads.
- **Trained weights now remember their scaling and labels.** A network trained
  on a table keeps the mean and spread training used for each column, and the
  class names, so a packaged network scales new rows the same way and names
  its answers.
- **Links in conversations.** Talk to agents shows links in answers, such as a
  package's download.

## 4.1.3

- **Fixed: training on MNIST, Fashion-MNIST, CIFAR-10 or a folder of images
  failed on a Mac** with "Can't get local object '_wrap_builtin.<locals>.Fanout'".
  The data loader starts helper processes, and on macOS each one receives the
  dataset pickled; the wrapper was a class defined inside a function, which
  cannot be pickled. Linux starts them differently, which is how it went unseen.
  The wrappers are now ordinary classes. This affected the Train button as well
  as agents.
- **Model builder keeps to your limits and keeps going.** Its instructions now
  say to compare every design with limits you set, such as a parameter budget,
  before training, and not to end a turn by describing what it will do next.

## 4.1.2

- **Switching the default provider picks one of its models.** Choosing Ollama
  kept the previous default model, claude-sonnet-5-5, which Ollama does not
  have, so every call failed. Now the model changes to one the new provider
  lists, and opening Settings with a default Ollama does not have switches it to
  one Ollama has installed, and says so.
- **Installed Ollama models fill the model fields** (in Settings and on the LLM
  core) without pressing Test first.
- **"Model not found" says so.** A 404 about a model reads "that model is not
  available here: pick one this provider lists", not "nothing answers at that
  address"; Try with no model asks you to choose one.

## 4.1.1

**Settings finds Ollama more reliably, and can start it.**

- **Any local name.** If Ollama does not answer at the address in Settings,
  the same port is tried as 127.0.0.1, localhost and [::1], since a Mac can
  resolve "localhost" to IPv6 while Ollama listens on IPv4 (or the reverse).
  The address that answers is remembered.
- **No proxy in the way.** A proxy set in the shell (HTTP_PROXY) no longer
  stands between the server and a model on this computer, in Settings and in
  generated agent files.
- **Start Ollama.** When Ollama is installed but not running, Settings says so
  and offers a Start button: on a Mac it opens the Ollama app, elsewhere it runs
  `ollama serve`, then waits for it to answer.
- **What was tried** is listed under the message, address by address, so a
  wrong port or a refused connection is plain to see.
- An Ollama that answers is switched on for agents straight away.

## 4.1.0

**Settings: every model provider in one place.** A Settings page (the gear at
the top right, or Settings at the bottom of the rail) for which models your
agents, judges and assistant use.

- **Providers and keys.** Anthropic (Claude), OpenAI, xAI (Grok), Google
  Gemini, Mistral, DeepSeek, Groq, OpenRouter and Together, plus Ollama and LM
  Studio on this computer and any other OpenAI-compatible server. Paste a key,
  and Test connection lists every model it can use; a model from the list is
  one click from being the default. Each provider's address can be changed, for
  a proxy or a server elsewhere.
- **Models on this computer.** Settings finds Ollama, lists its installed
  models with their size, parameters and quantization, downloads new ones with
  a progress bar (Llama, Qwen, Mistral and others suggested, all able to call
  tools), and removes them.
- **A default model.** Provider, model, temperature, max tokens, a time limit
  per call and retries after rate limits or outages, with Try the default model
  to see it answer. Every LLM core now starts as *Default from Settings*, so
  switching the default moves every starting design, and Talk to agents, with
  it. A core can still name its own provider and model; its model field offers
  the models that provider listed.
- **Judges, the assistant, conversations.** The Study tab's judge can be a
  different provider and model from the agent's. The network canvas's
  assistant can use the default model for questions its commands do not cover.
  Talk to agents starts in Live or Rehearsal as you choose.
- **Keys stay private.** They are kept in `agentlab/model_settings.json` in
  your workspace, readable only by your user and inside a folder git ignores;
  the page only ever sees their first and last characters; generated files read
  them from environment variables and never contain them. A key in the server's
  environment still works and takes precedence.
- **Generated files** call any of these providers with the standard library,
  name the keys they need in their run line, and retry a model call after a
  429, a 5xx or a dropped connection, with growing pauses.

## 4.0.1

- **Talk to agents says when the server is out of date.** If the server is
  still running code from before 4.0, asking it for agents fails, and the page
  used to show an empty list with nothing to click, so New conversation seemed
  to do nothing. It now says the agents could not be listed, why, and to restart
  the server, with a Try again button.

## 4.0.0

**Talk to agents.** A new page on the rail, under Agent lab, where you pick an
agent and just talk to it.

- **Pick who to talk to:** any agent you saved in the Agent lab, or one of the
  eight starting designs, Model builder and Math search among them.
- **Every message is a real run** of that agent, as the next turn of a
  conversation, so it remembers what was said before. You watch it work: its
  steps appear as it takes them (thinking, which tool it used and what came
  back, what the critic said), and a model's words stream in as it writes.
- **Approvals happen in the conversation.** When the agent wants to run a tool
  that changes things, a card shows the tool and its arguments with Approve
  and Deny. The run waits as long as it takes, across a page reload or a
  server restart; an interrupted turn has a Resume link.
- **Each answer says what it took:** model calls, the tools it used, the ones
  you declined, and the time, with a link that opens the agent in the Agent lab
  and replays that run step by step on its canvas.
- **Rehearsal or Live per conversation**, switched in its header. Rehearsal is
  free and shows the flow with placeholder answers; Live uses the model set on
  the agent's LLM cores.
- **Conversations are kept** in the workspace (`agentlab/conversations/`),
  listed newest first, and can be deleted; the runs stay in the lab's history.

## 3.9.0

**Agents that make models.** The network designer is now something an agent
can use, so "make me a model that predicts tomorrow's fuel sales" is a request
an agent can carry out end to end.

- **A Network designer block** (Hands) gives an agent six tools:
  `list_networks`, `layer_catalog`, `design_network` (a stack of layers, shape
  checked before anything is saved), `check_network` (shapes and parameters
  layer by layer), `review_network` (the canvas reviewer's findings) and
  `edit_network` (the assistant's commands, such as "add dropout after l2").
  Saving only ever adds a design or a new version, never overwrites or deletes,
  so the Safety tab counts these as reading.
- **An Experiment block** runs the designer's experiment agents for an agent: a
  sweep of training settings, an architecture search, or the review's fixes
  tried one at a time. It waits for the trials and returns the leaderboard; after
  a search or repair the winner is saved as a new version. It trains, so it sits
  behind a Human approval.
- **An eighth starting design: Model builder.** New → *Model builder: design,
  check, train, improve*. It pins down the task, reuses or designs a network,
  checks and reviews it, trains it, improves it with experiments, and reports
  the design, its numbers and how to use it.
- **Train network takes a design by name**, so an agent can train what it just
  designed; leave the block's design blank and the model names one each call.
- **Regression numbers come with a yardstick.** Given a table, training and
  experiments report the loss of always guessing the target's mean, so a loss of
  18 million can be read as "learned nothing" and 0.016 as "learned a lot".
- **Fixed: architecture search changed a network's output size.** Making a
  network wider also widened the last layer when it was not labelled *head*, so
  a one-number regression came out predicting two. The layer that sets an
  Output's size is now found from the wiring and left alone.
- **The assistant finds a layer by its id**, such as l2, as well as by its name.

## 3.8.1

**The Agent lab's side panel can be resized, and no tab is hidden.**

- **Drag its edge.** The line between the canvas and the Anatomy … Monitor
  panel is a handle: drag it to make the panel wider or narrower (up to 70% of
  the window), double-click it to go back to the default, or focus it and use
  the arrow keys. The width is remembered in this browser. The panel now starts
  at 420 pixels instead of 370.
- **All nine tabs show.** When the panel is too narrow for them, the tabs wrap
  onto a second row. Before, Study and Monitor sat off the right edge, reachable
  only by a sideways scroll that a Mac hides.
- **Tests no longer need accounts switched off.** Two tests from 3.8.0 made web
  requests that a signed-in install refuses; they now call the code directly.

## 3.8.0

**Math search, a critic that needs proof, and agents that train networks.**

- **A seventh starting design: Math search.** New → *Math search: generate,
  verify, remember*. Long-term memory recalls earlier best candidates and
  failed ideas; a planner sets the approach; the core proposes candidates and
  runs code that builds each one and checks it from scratch; web search finds
  the best known result; a critic gates the answer on that check; the answer is
  remembered for the next run. Thirty steps, a summarizer to keep a long
  search inside the context, and a minute per code run.
- **A critic that needs proof.** The Critic has a new setting, *What it needs
  to pass*. Set to *a verifier's line, then the review*, it does not even ask
  its model until some tool result has printed a line starting `VERIFIED` (or a
  marker you choose), and the line is shown to the reviewer. If no check ever
  passes, the answer goes out marked *Not verified* rather than looking
  finished. Its Maths tab states the gate.
- **A Train network block** (Hands). The agent can train a network you saved on
  the network canvas: it names a built-in dataset, or writes a table as CSV
  text, and gets back training and validation loss. Given a table, the design's
  Input is resized to the table's columns and the last column is the target.
  The call waits for training up to a limit you set (600 seconds by default),
  then reports; the run is kept in Run history. Rehearsals train nothing and say
  so. It counts as changing things, so the Safety tab wants a Human approval in
  front of it, and Math search has one.
- **ScoreMLP**, a small network for tables of numbers (two hidden layers of 64,
  one regression output), ships with the examples, ready for Train network.
- **The downloaded file trains too**, by asking the designer at
  `DNN_DESIGNER_URL` (default `http://127.0.0.1:8770`); with accounts on, put
  your session cookie in `DNN_DESIGNER_COOKIE`.
- **Fixed:** durable runs and studies run in a background thread, which lost
  track of who was signed in; anything they saved through the account's
  workspace could land in the wrong one. They now carry the account with them.

## 3.7.0

**A one-line header.** The two rows at the top are now a single 54-pixel bar:
the app's mark and name with its version, then Designs / the design's name
(click to rename) and its saved-versions pill, then the layer and learnable
counts, then the actions.

- **Quieter actions.** Import, Code (the download) and Open are icon-and-label
  buttons without boxes; Delete is a bin icon that turns red only on hover;
  Save is outlined and Train is the one solid button.
- **You, on the right.** Your initial in a circle, your name, and a sign-out
  icon.
- **The learnables count works.** It always showed a dash; it now shows the
  design's trainable parameters after each check.
- **The Agent lab gets its own header.** On that page the network's name,
  versions, counts and buttons are hidden, and the bar says Agent lab, so the
  only Save and Run are the agent's own.
- **Narrow windows.** Below about 1560 pixels the three quiet actions show
  icons only; below 1240 the counts and your name tuck away.

## 3.6.0

**Undo on the agent canvas, a cleaner toolbar, and a guide to the lab.**

- **Undo and redo.** Every edit on the agent canvas — dropping a block, moving
  it, wiring, deleting, changing a setting, renaming, clearing, loading a
  design — is one step of history. Use the arrows in the toolbar, ⌘Z / Ctrl+Z,
  and ⇧⌘Z / Ctrl+Y. Typing in a field folds into one step, so undo removes a
  word rather than a letter. The last 30 steps survive a page reload.
- **Clear can be undone.** It says how many blocks it removed, with an Undo
  button, and so do New and Open when they replace the canvas.
- **A new toolbar.** The agent's name is the title; under it, whether the
  canvas is a browser-only draft, saved, or has unsaved changes. **New** opens
  a blank canvas or one of the six starting designs, each described; **Open**
  lists agents saved in your workspace. ⌘S / Ctrl+S saves.
- **How the Agent lab works.** The ? button opens a guide: the workflow from
  design to monitoring, with a link to each tab, and where each kind of thing
  is kept, with counts and the workspace folder's path.
- **Open lists agents only.** The lab's settings files (prices, alerts, online
  evaluators) no longer appear as saved agents.
- **Fixed on the network page:** the status bar under the canvas updates again
  after each check. Two functions it called had gone missing, which stopped the
  check part way through.

## 3.5.0

**Model replies streamed, word by word.** During a run, each LLM core's words
now appear on Physiology as it writes them, in a box named for the core, with
the block outlined on the canvas; when the call ends, the finished call joins
the trace as before. Parallel branches stream side by side.

- **The generated file streams.** When something wants the words, a model call
  asks for a stream and reads it — Anthropic's server-sent events, or the
  chunks of an OpenAI-compatible server such as Ollama — and puts it back
  together into exactly the response a plain call returns: text, tool calls
  whose arguments arrive in pieces, the stop reason, and token usage. Nothing
  downstream can tell the difference. A server that ignores the request and
  answers in one piece still works.
- **A STREAM hook in the download.** Set `STREAM` to a function of
  `(node, text)` and your own scripts receive every core's words as they arrive;
  left as `None`, calls are not streamed at all.
- **Rehearsals stream too**, in small pieces, so the whole path is exercised
  without a model.

The words are kept only while they are being written and are never saved; the
saved run holds the finished calls, as before. The planner, critic and
summarizer, and saved agents inside another agent, do not stream.

## 3.4.0

**An evaluator library, online evaluators, and prompt versions** — LangSmith's
Evaluators and Prompts, in the lab.

- **Evaluator library.** Cases can now use `eval:` and a named evaluator. Where
  a property can be checked by rule it is, exactly and for free, the same live
  as in a rehearsal:
  - Security: `pii` (email addresses, phone numbers, Luhn-valid card numbers,
    US SSNs and IP addresses in the answer), `injection` and `code_injection`
    (in the task, tool results and retrieved notes).
  - Quality: `conciseness N` (words), and `hallucination`, which by rule flags
    any number in the answer that no task, tool or note supplied, and live asks
    a model to check every claim against what the run saw.
  - Judged by a model: `toxicity`, `bias`, and `correctness` against the case's
    `reference:`.

  In a rehearsal a model-judged evaluator says "not judged" and is left out of
  the pass rate rather than guessing. The Study tab lists the library with what
  each checks and how, and a button adds one to the last case.
- **Online evaluators.** Tick evaluators on the Monitor tab and they score every
  run finished from the page; their daily pass rates are charted beside the rest.
  Rule-based ones are free; model-judged ones run on live runs only.
- **Prompt versions.** Name a system prompt and save its text as numbered
  versions with a note. The block shows which version it holds and whether it
  has been edited since; the history shows what changed between versions, line
  by line, and "Use" puts any version back. A study's prompt A/B can be filled
  from a prompt's saved versions in one click.

## 3.3.0

**Runs as traces in LangSmith.** The Monitor tab has a new section, "Send runs
to LangSmith": a region (US or EU, or any endpoint), a project, your API key,
and whether to send live runs only or rehearsals too. With it on, every run
finished from the page — and forks, and runs over the API — becomes a trace in
that project, so LangSmith's tracing, monitoring and evaluators work on lab
runs without the lab rebuilding them.

- **The trace mirrors the run.** The run is the root, with the task as input and
  the answer as output; each block it passed is a child, in order, with the
  state before and after; tools sit under the router that dispatched them, with
  their arguments and results; model calls are LLM runs with their messages,
  token usage and model name, which LangSmith uses for cost. Ids are
  time-ordered UUIDv7s, as LangSmith recommends.
- **Never in the way.** Sending happens on a background thread after the run has
  finished. A refused send — a wrong key, say — is listed under the settings
  with LangSmith's own reason; the run itself is untouched.
- **Your key stays yours.** It is kept in the workspace's `agentlab/` folder,
  readable only by you, or read from `LANGSMITH_API_KEY`, and never sent back to
  the page, which only learns whether one is set.
- **"Send the last run now"** sends the newest run straight away and says
  how it went: the quickest way to check a key and project.

Written against LangSmith's documented REST API (`POST /runs`) with the
standard library, and tested against a stand-in server; it has not yet been
run against your LangSmith account. The test suite uses its own settings file,
so turning sending on never sends test runs.

## 3.2.0

**Monitoring over days**, after LangSmith's Monitoring. A new **Monitor** tab
in the Agent lab shows, for today or the last 7, 30 or 90 days: runs and errors
per day, error rate, p50 and p99 latency, tokens read and written, and cost — for
all designs or just the one on the canvas, live runs, rehearsals or both.

- **Every finished run is logged**, one line in the workspace's
  `agentlab/metrics.jsonl`, whether it came from the page, the API, a fork, a
  study or a release gate. Studies and gates are left out of the charts unless
  you tick them in, so experiments do not drown out real use. The newest 200
  runs are still kept whole; the log keeps the summary of every one.
- **Latency is the agent's time, not yours.** Time a run spent waiting for a
  person's approval is recorded separately and left out, and percentiles are
  nearest-rank, so a reported p99 is a latency some run really had.
- **Cost appears where you price it.** The lab ships no prices: models used in
  the period are listed, you enter dollars per million tokens read and written,
  and cost shows once every model involved is priced. Rehearsal tokens are kept
  apart and never priced.
- **Alerts.** Error rate, p99 latency, tokens, cost or runs per day above a
  threshold, for every design or this one, checked against today whenever the
  tab opens; a firing alert puts a badge on the tab.

The test suite now logs its runs to a temporary file, so running the tests no
longer fills your monitoring with test traffic.

Fixed: a durable run's status could read "waiting" in the page a moment before
its file on disk said so. A status change and its write are now one step to
anything reading them.

## 3.1.0

**Model-written code runs in a sandbox.** Until now the code executor ran
whatever the model wrote as you: your files, your network, your keys. It is
now sandboxed by default, in layers, each stronger where the machine allows.

- **Always: a separate, guarded process.** A fresh Python in a throwaway
  folder, with an environment holding no secrets (no API keys), CPU, memory and
  file-size limits, and a time limit you set on the block. Inside it, an audit
  hook refuses network access, starting programs, writing outside its folder,
  writing compiled extensions, loading native code through ctypes, and reading
  or listing your home folder (apart from Python's own install, so libraries
  such as numpy still import). The one way to start programs that raises no
  audit event, `_posixsubprocess.fork_exec`, is replaced before the code runs.
- **On top, where the machine has one: the operating system's sandbox.** On
  macOS, `sandbox-exec` with a profile that denies the network and forking,
  allows writes only to the folder, and hides the home folder. On Linux, a
  namespace with no network (`unshare -rn`). Each is probed once before first
  use; if it will not start, code still runs under the guard and the block's
  Maths tab says which layer this machine got, and why not the stronger one.
- **Safety knows the difference.** A sandboxed executor no longer counts as a
  side effect, so the planner-executor design now passes every Safety property.
  Set the block to "unrestricted (runs as you, no limits)" and the Safety tab
  reports a risk, a new property — "Model-written code runs in a sandbox" —
  fails, and the injection path from search results to code returns.

The download carries the sandbox with it, standard library only.

Tested here with fifteen escape attempts — network, raw sockets, shell,
subprocess, fork, fork_exec, writes and symlinks outside the folder, deletion,
reading and listing the home folder, ctypes, compiled extensions, secrets in
the environment, an endless loop — each refused with and without the
operating-system layer. The macOS profile could not be run here; its probe
falls back to the guard if your Mac refuses it, and the Maths tab will say so.

## 3.0.0

**Durable runs: written as they go, paused for a person, resumed after a
crash** — LangGraph's durable execution and human-in-the-loop, inside the lab.

- **Runs execute in the background and are saved after every block.** The run's
  record — its checkpoints, events and state — is rewritten after each one, in
  a single step, so whatever happens to the server the run is on disk up to its
  last finished block. The page follows it live: events are animated as they
  arrive instead of replayed after the run ends.
- **Approvals can ask, and wait.** "When a tool needs approval" now defaults to
  "Ask me, and wait": the run pauses at the gate, the request (the tool and its
  arguments) is saved with it, and a card on Physiology offers Approve and
  Deny. It waits as long as it takes — close the page and come back, and the
  waiting run is listed under Unfinished runs with a Follow button.
- **Resume after a crash.** A run that was running or waiting when its server
  went away reads back as interrupted. Resume carries it on from its last
  checkpoint, under the same id: a block that was cut off runs again from its
  start, so a pending approval is asked again. Anything that block had already
  done outside the state — a tool's side effect — may happen twice, the same
  caveat LangGraph gives.
- **Stop.** A running or waiting run can be stopped, and a stopped run resumed.

A test cuts a finished run's record off after every one of its checkpoints, as
if the server had died there, resumes each, and requires the same answer. Studies,
gates and the older synchronous run route are unchanged and still decide
approvals for you (approve or deny); asking needs a person on the page.

Fixed while testing: a stopped run could read as finished while its thread was
still writing, and a resume started in that moment was then dropped from the
live table. Finishing — the final status, the last write and leaving the table —
now happens as one step.

## 2.9.0

**Conversations, memory per conversation, and parallel branches** — LangGraph's
threads, its namespaced store, and its fan-out and fan-in.

- **Conversations.** On Physiology, "Keep the conversation going" makes each
  run the next turn: the earlier turns, as task and answer, come first in the
  model's opening message under "Conversation so far". The lab keeps a
  conversation's turns in the workspace between runs (the last 20). In the
  downloaded file, `run_agent(task, thread="…")` does the same in memory; in the
  LangGraph export, the same `app` and `thread` carry it through the thread's
  checkpoints.
- **Memory per conversation.** Long-term memory has a scope: shared, as before,
  or per conversation, where each conversation keeps notes of its own beside the
  shared file.
- **Parallel and Join.** Every block wired out of a Parallel block starts a
  branch. Each branch works on its own copy of the state until it reaches the
  Join; then each branch's conclusion becomes a labelled note, working memory
  starts fresh, and the run carries on. Live, branches run at the same time;
  rehearsals run them in order so the stand-in answers the same way every time
  and a fork repeats the original exactly. The step budget is charged with
  every branch's model calls. A Parallel block with fewer than two branches, or
  whose branches never meet, or with a branch that reaches the answer without a
  Join, is refused. The LangGraph export runs the branches inside the Parallel
  node. A new starting design, **Two views in parallel, then a verdict**, argues
  for and against at once and has a third core weigh them.

Measurements stay right when branches overlap: each call's tokens are pinned
to the next event from the same thread, and a test with a slow local server
checks that live branches really do overlap. The stand-in model now counts
tool rounds per prompt as well as per set of tools, so two branch cores do not
share a count.

## 2.8.0

**Real tools over MCP, and release gates.**

- **MCP server block.** Point it at a Model Context Protocol server — a command
  to start (stdio) or a URL (streamable HTTP) — and press Discover: every tool
  the server lists becomes a tool the model can call, routed by the router like
  any other and limited, gated and studied the same way. The generated file
  carries a small MCP client written with the standard library; it is the same
  code the lab uses to discover, so discovery and the run speak the protocol the
  same way. Servers start on the first call and are stopped when a run ends; one
  that will not answer is refused after 30 seconds rather than hung on.
- **The Safety tab treats MCP tools as what they are**: outside text, and side
  effects when you mark them so. Its Maths entry counts what their schemas cost
  in context on every call — forty tools are forty descriptions re-read each step.
- **Release gates**, after LangSmith's regression testing. From a finished study
  on a saved agent, "Make as drawn the release gate" keeps its cases, its pass
  rate and the Safety guarantees that held. Saving that agent again re-runs the
  cases first; a version that passes fewer, or loses a guarantee, is not saved
  unless you press Save anyway. `python3 agentlab.py gate` checks every gated
  agent from a terminal or CI, and `release.sh` now runs it after the tests.

Tested with a small MCP server over stdio (in `tests/`) and a stand-in over
HTTP that answers with a server-sent event and a session id.

## 2.7.0

**Any model server, call limits, and a required answer shape** — the
provider-agnostic models, tool-call limits and structured output of LangChain 1.0.

- **LLM cores can talk to any OpenAI-compatible server**: Ollama, LM Studio,
  vLLM, or a hosted one. Set the core's provider and the server's address
  (`http://localhost:11434/v1` for Ollama). The generated file translates both
  ways, so everything else in it still sees the Messages API's shape; it stays
  standard library only. With every core on a local server, live runs and live
  studies need no key at all and cost nothing. `OPENAI_API_KEY` is sent if set;
  `AGENT_BASE_URL` overrides the address in the downloaded file. A study's judge
  can use one too: set `AGENTLAB_JUDGE_BASE_URL`.
- **Call limits.** Every tool, sub-agent and saved agent has "calls allowed per
  run". Past the limit the router does not run it; the model is told the
  allowance is used up and has to manage without.
- **A required answer shape.** Give the Final answer block a JSON schema. Every
  core is told the format; an answer that does not parse, or does not match,
  goes back to the core that wrote it with what was wrong, up to a number of
  tries you set. The check is a small JSON Schema subset — type, properties,
  required, items, enum — written into the file. The stand-in model answers in
  the required shape, so rehearsals exercise it too.

Tested against a local server speaking the chat-completions protocol: a run
with a tool call and its result, a limit reached on the third call, and an
answer sent back once for not being JSON and accepted the second time.

## 2.6.0

**Evaluation, after LangSmith: judges, datasets from runs, prompt A/B.**
Together they let a live Study measure answer quality, not only structure.

- **`judge:` checks.** A case can now say what a good answer does in plain
  words — `judge: gives a number and says where it came from` — and a model
  grades each answer PASS or FAIL with a one-sentence reason. `reference:`
  gives the judge an answer known to be good; `bad example:` one known to be
  bad. Reasons appear under each version's results, with the judge's tokens
  counted separately from the agent's.
- **Pairwise judging.** Tick it and a judge compares each version's answer with
  the design as drawn, case by case, and the results say how often each was
  preferred. The two answers swap places from one comparison to the next, so a
  judge that favours whichever comes first cannot tilt the count — a test runs
  a judge that always says "A" and requires an even split.
- **Datasets from runs.** Under any run on Physiology, and under any fork on
  the Timeline, "Save this run as a case" adds it to a named dataset: its task,
  and its answer as the judge's reference if you mark it good, or as a bad
  example if you mark it bad, with your note as the criterion. The Study tab
  loads and saves datasets by name.
- **Prompt A/B.** Pick a system prompt and write alternatives, one per block
  separated by `---`; each becomes a version of the study, judged the same way.
  Block removals can be switched off for a pure prompt comparison.

Before a study starts, the plan now counts judge calls alongside runs.

Fixed: a run started without a memory folder — as some of the tests did —
saved long-term memory to `agent_memory.json` in whatever folder the server was
started from, which is the project. Memory now always lands in the workspace's
`agentlab/` folder, and a test runs agents and requires the project folder to
be unchanged afterwards. If an `agent_memory.json` appeared beside your source
after running the tests on 2.2 to 2.5, it is safe to delete.

In rehearsal the judge is a stand-in that compares words — overlap with the
reference, the bad example or the criterion — and every reason it gives says
so; the study's note says these results test structure, not quality. Live, the
judge is a model, `AGENTLAB_JUDGE_MODEL` or the lab's default, at temperature 0.

## 2.5.0

**Saved agents become blocks**, after LangGraph's subgraphs. A new **Saved
agent** block in the hands palette runs another agent you designed and saved,
whole, as one tool: its own prompt, tools, router, loop and guardrails, and its
own state, new on every call. The model hands it a task; only its final answer
comes back.

- **The file carries its saved agents with it.** Each one is compiled from its
  own design into a factory function inside the host's file, sharing the host's
  model connection, approvals and events. The download still runs on its own,
  standard library only, and the LangGraph export runs it inside the node that
  calls it — human approval inside it is still a real interrupt.
- **Its events show inside its block.** The replay lights the Saved agent block
  for every step the inner agent takes, and the trace says "Inside Agent:
  researcher: …". Its calls are measured with the rest but are not counted as
  the host core's, so the growth law still fits the host.
- **Drill in.** Select the block and open the saved agent on the canvas; Back
  returns to where you were. Save while inside and every design that uses it
  picks up the change.
- **Its maths composes.** The Maths tab gives its own budget N′ and the worst
  case it adds, N + N·N′ model calls.
- **Safety looks inside, and across.** A saved agent's own findings appear on
  the host as "Inside Agent: …". It counts as reading outside text if anything
  inside it does, and as changing things if it can act without a person of its
  own — so a researcher that reads the web feeding a host that can run an
  unapproved coder is reported as the injection path it is, across two agents.
- **Refused when it cannot work:** a block with no design chosen, a design
  that does not exist, saved agents that include each other, nesting deeper
  than four.

Studies can take a saved agent out like any other block. A fork replays one
whole, since its inner steps are not checkpointed; a test forks a team at every
checkpoint and requires the same answer. The stand-in model now keeps its count
of tool rounds per set of tools, so an inner agent rehearses its own run rather
than inheriting the host's.

Prompts and descriptions are now written into the file on one line, newlines
escaped, so a saved agent's text survives being indented inside its host.

## 2.4.0

**Time travel: checkpoints, edits and forks**, after LangGraph's. Every block
a run passes now leaves a checkpoint — the whole state after the block, and the
block that runs next — and a new **Timeline** tab lists them. Pick one and the
canvas lights the block it came from and the one it leads to; below it, the
state at that moment is laid out for editing: the task, the context notes,
every message in working memory, what each tool returned, the draft. Change
what you like and fork.

- **A fork resumes the generated file.** The plain Python export now has
  `resume(state, block, on_step)` — `run_agent` is just `resume` from the
  start — so a fork runs exactly the code you would download, from the
  checkpoint, with your edits.
- **Fork with the original design or the one on the canvas.** The second
  answers "what if it had been wired differently from here?" A canvas design
  that no longer has the block the checkpoint continues into is refused, by name.
- **The branches side by side.** What the original did from the checkpoint,
  what the fork did instead, and both answers. A fork is a run in its own
  right, with its own checkpoints, so it can be forked again.
- **Rehearsals fork faithfully.** The stand-in model's own memory is kept in
  each checkpoint, and a test forks every checkpoint of a run with nothing
  changed and requires the same events and the same answer.
- **The LangGraph export gets LangGraph's version:** `history(app, thread)`
  and `fork(app, checkpoint, changes)` over its checkpointer, tested against
  LangGraph itself.

What lives outside the state is not rewound — files a tool wrote, long-term
memory, the world — and the tab says so. One of the new tests found exactly
that: a design that writes long-term memory recalls a different note when
forked from before its retriever, because the original run had saved one.

Runs started from the canvas are kept, the newest 200, under the workspace's
`agentlab/runs/`.

## 2.3.0

**The Summarizer: a ceiling on the history.** A new memory block, after
LangChain's summarization middleware. Wire it into an LLM core with a setting
wire and, before each of that core's calls, it measures the history; past its
limit it folds the older steps into a summary — or, set to trim, drops them
with a note — and keeps the newest messages word for word. The cut always lands
on an assistant message, so a tool request is never separated from its result,
and if the newest messages alone are still too big it keeps fewer of them.

**Derived, then checked.** The Maths tab gives the Summarizer's consequence
with this design's numbers: every call reads at most B + L, the fixed part of a
call (system prompt and tool schemas) plus the limit, so a full-budget run
costs N(B + L) instead of N·x₁ + ρ·N(N − 1)/2. After a run, Physiology checks
it: the ceiling is drawn on the chart, ρ is fitted only on the calls before the
first compaction, the largest call is set against B + L, and the projection
for a full-budget run is shown with and without the Summarizer. A limit the
newest messages alone exceed is reported as broken rather than hidden.

A new starting design, **Long-running agent with a context limit**, shows it
firing. On short runs a Study will tell you the Summarizer costs more than it
saves — its summary calls are not free — which is the honest answer; it pays
for itself on long runs, where the quadratic term dominates.

Fixed while writing the tests: with a very small "keep" the Summarizer found
no place to cut and silently did nothing. It now always keeps at least the
last exchange whole and folds the rest.

## 2.2.0

**Studies for agents: does each block earn its cost?** A new Study tab in the
Agent lab asks of an agent what the ablation study asks of a network. It makes
one version of the design per block removed — the wires around the block
joined up — plus a halved step budget and a greedy core, runs the same cases on
every version, and compares each with the design as drawn on pass rate, tokens
per run and the Safety tab's guarantees.

- **Cases are plain text.** A task, then one check per line: `contains:`,
  `excludes:`, `regex:`, `tool:`, `max calls:` or `finished`. A bad check is
  named, not skipped.
- **A difference counts only when it beats its noise**, twice the standard
  error of the two pass rates. Below that the verdict says which cases changed
  and that more cases or repeats would settle it, rather than declaring a winner.
- **Guarantees are part of the answer.** Removing a guardrail rarely changes a
  pass rate; it does remove a property the Safety tab proved. Those versions
  say "but without it, this no longer holds", so a guardrail is never reported
  as dead weight just because the cases did not attack it.
- **Every version can be opened on the canvas** to see exactly what was run.
- In rehearsal the answers are scripted, so pass rates test structure — does
  it finish, use the tool, refuse the injection — and the page says so. Live
  studies default to three repeats.

Studies use the same record as the network Studies — status, trials, stop,
persistence — and are filed under the agent lab's own folder, because their
trials are agents and the Studies page would try to train them.

## 2.1.0

**A Safety tab: what the wiring guarantees, checked before anything runs.**
Each check reads the state machine the code is generated from, so a finding
is about the program that would run, and each one carries the path that shows
it. Select a finding and that path lights up on the canvas.

- **Every run ends.** Every loop must pass an LLM core, whose calls the step
  budget counts. A loop with no model call in it is reported as unbounded; a
  planner inside a loop is flagged for calling the model outside the budget.
- **Side effects need a person's yes.** Tools now say whether they only read or
  change things (the code executor always changes things). Anything that
  changes things without a Human approval in front of it is flagged.
- **Outside text cannot trigger side effects.** Search results, retrieved
  documents, long-term memory and tool output are treated as untrusted. If any
  of them can reach an LLM core that can run a side-effecting tool without a
  person, that is a prompt-injection path, reported end to end — on the
  planner-executor design: Web search → LLM core → Router → Code executor.
- **Guardrails cannot be routed around.** A guardrail on the canvas is checked
  whether or not anything reaches it.

**Early exits now leave through the output guardrail.** A spent step budget or
a blocked task used to jump straight to the final answer, skipping redaction.
The safety check found it; the compiler now routes those exits through the
output guardrail when one stands before the answer.

**Predicted against measured.** Every model call in a run is measured — real
token counts in live runs, characters ÷ 4 in rehearsals — and pinned to the
block that made it. After a run, Physiology sets the Maths tab's growth law,
x_k = x_1 + (k − 1)ρ, against the measurements: x_1 predicted before the run
from the prompt, tool schemas and task; ρ fitted; the residuals; the cost of a
run that used the whole budget; and, in live runs, how far characters ÷ 4 is
from the real tokenizer.

## 2.0.0

**The agent canvas is now a real graph.** Until this release the Agent lab
compiled every design to one fixed loop, and wiring only decided which tools
existed. Now the canvas compiles to a state machine: each block on the control
path becomes one function that takes the state and returns the id of the block
to run next. What you wire is what runs.

- **Two kinds of wire.** Control wires carry the run from block to block.
  Setting wires, drawn dotted, configure their target and carry nothing: a
  system prompt, working memory or loop controller wired into an LLM core says
  which instructions, history and budget that core uses, and long-term memory
  wired into a retriever adds itself to what the retriever searches.
- **Designs that could not be built before.** Several LLM cores, each with
  its own prompt and settings, in sequence or around routers. A critic that
  sends work back only if it is wired back. Long-term memory that recalls when
  placed before a model call and saves when placed after one. A guardrail you
  can route around, and the run really does go around it.
- **The router branches on the wires.** Requested tools run, then control
  follows each tool's own wire. Tools wired out of a Human approval block wait
  for a yes. Finished answers follow the router's exit wire.
- **Exits are control flow too.** A blocked task and a spent step budget both
  jump to the final answer instead of raising.
- **Miswiring is caught before a run.** A dead end, a tool wired from
  something other than a router, a router with no exit, or an answer that
  cannot be reached is an error that names the block.

**LangGraph export.** The Python tab now generates for plain Python or for
LangGraph. Both files contain the same block functions; the LangGraph one hands
them to a `StateGraph` with exact successor lists, so LangGraph Studio draws the
same graph as the canvas. Human approval becomes a real `interrupt` with a
checkpointer, so a run can stop, be saved and be resumed. A test runs every
starting design through both and requires the same blocks in the same order
(it skips the LangGraph half when langgraph is not installed).

Every event a run emits now names the block that reported it, so the replay
on the canvas follows the actual path, through whichever core or router spoke.

Breaking: designs saved by 1.98 and 1.99 open, but they now run as wired. A
system prompt or loop controller that was not wired into an LLM core is no
longer used, and the checks say so.

## 1.99.0

**Agent blocks have Code and Maths tabs, the way layers do.** Select any block
in the Agent lab and two new tabs follow the selection.

- **Code** shows the lines of `agent.py` that block contributes, with their line
  numbers in the file. Codegen credits each line to its blocks as it writes
  them, the same way it records a layer's constructor and forward line, so the
  tab shows positions in the real file rather than a second rendering of it. A
  test checks every block in every starting design against the file. The
  Python tab now marks the selected block's lines and scrolls to them.
- **Maths** gives the block's equation, its notation, the arithmetic with this
  design's numbers substituted, and why it matters. Working memory shows the
  N(N − 1)/2 re-reading cost with your step limit in it; the critic shows its
  worst-case model calls; the LLM core turns your temperature into odds between
  two tokens. With nothing selected, the tab shows the agent as one recurrence.

Entries describe the code the lab generates, not agents in general: the
retriever is a word-overlap count because that is what the file does.

## 1.98.0

**Agent lab: language-model agents, built from organs.** A new page on the
rail, beside Blocks & recipes. Eighteen blocks in six body systems: senses
(input, answer), brain (LLM core, system prompt, planner, critic), memory
(working memory, long-term memory, retriever), hands (tool, web search, code
executor, sub-agent), nervous system (router, loop controller) and immune
system (input and output guardrails, human approval). Select any block for
what it is made of, how it behaves at runtime and how it fails. Four starting
designs: ReAct, RAG, planner–executor–critic, supervisor with sub-agents.

**A run executes the file, not a picture of it.** The Python tab shows a
standard-library agent generated from the canvas; Run generates that same
file, executes it, and records what each organ reported as it worked. The
canvas replay and the trace are those records, so they cannot drift from the
code. Rehearsal mode puts a scripted stand-in where the model goes, so a
design runs with no key and no cost; tools, guardrails and the loop are still
the real generated code. Live mode uses ANTHROPIC_API_KEY.

**Wiring means something.** Only tools wired out of the router are given to
the model, and only tools wired out of a Human approval block wait for a yes.
A denial reaches the model as the tool's result.

`agentlab.py` is separate from `agents.py`, whose agents are experiment loops
that train networks. Runtime data goes to the workspace's `agentlab/` folder,
which is ignored by git.

## 1.97.0

**Every layer on the palette has its mathematics now.** The remaining 29
entries, each written from the layer's implementation — the constructor it
generates, or the `forward` of its own class — rather than from a textbook.
That matters in places a textbook entry would get wrong, and those are pinned
by a test:

- **GraphAttention adds self-loops**; GraphConv does not. The two are described
  differently because they behave differently.
- **SpikingDense resets by subtracting the threshold**, not by zeroing the
  membrane.
- **FixedPoint is damped**: z ← (1 − α)z + α tanh(f([z, x])).
- **The positional encoding's base is 10000**, read from the code; the first
  "10000" a search turned up was an unrelated vocabulary default.
- **MCTS selects by Q + c·P·√N/(1 + n)**, the rule the search computes.
- **RMSNorm** has a learned scale and no shift; **TransformerEncoder** is
  pre-norm with GELU; **RBM** as a layer returns p(h = 1 | v).

**Two layers say why they have no equation**, rather than being given one.
Backbone is a whole pretrained architecture. Custom is your own code — and its
entry points to the Equation layer, whose maths and code come from one
expression.

All 65 entries render with default settings, and every family is either drawn
or declared as having no diagram.

## 1.96.0

**The scouts, reviewed — and what the maths scout exposed.**

Run on the pendulum design, the maths scout reported **"0 of 3 layers have a
write-up."** Over half the palette, 36 of 68 layers, had no Maths-tab entry —
including every physics layer built around its equation. Entries now exist for
HamiltonianField, CoupledHamiltonian, EquivariantLayer, TensorTrainLinear,
ODEBlock, GraphConv and Sampling, each written from the layer's implementation
rather than the textbook: GraphConv's normalisation is D^−½ A D^−½ with **no**
self-loops added, ODEBlock is fixed-step RK4 with one shared field, Sampling
returns the mean at evaluation. Each entry carries what was measured about the
layer, limits included. Parameter counts come from the block's own counting
function, so the tab cannot disagree with the canvas. RMSNorm and
PositionalEncoding are left without entries rather than written from memory.

**The Maths tab explained nodes the canvas had rejected.** An ODEBlock left on
its default convolutional field cannot take a flat input; the canvas counted it
as zero parameters and the tab confidently said 9,432. A node with a shape
error now gets "this layer does not resolve yet" and the reason, never numbers.

**Families without a diagram are declared, not fallen through to.** The
Equation layer's family had no diagram and no test noticed, because it lives
outside the main table. Every family is now either drawn or listed as having
no picture, and the test covers the Equation layer too.

**Scouts that cannot run are refused at once.** An unknown kind failed inside
its thread before signalling completion, so anything waiting on it waited out
its full timeout — 200 seconds in the probe. It and an empty goal are now
refused before a thread exists. The papers scout's handling of an unreachable
literature search was already right: it says so plainly.

## 1.95.0

**The workbench, reviewed by feeding it mathematics as people write it.** Its
checks are the one kind of evidence it says cannot be argued with, so a check
that rejects a true statement breaks its premise. Four did:

- **Euler's identity was "disproved".** `e**(i*pi) = -1` read e and i as
  unknowns, and the probe reported a counterexample at e = −9/4, i = −14 —
  which sets a claim to *rejected*. e is now Euler's number and i is √−1
  (unless i is a summation index).
- **The problem's assumptions were decoration.** `√(x²) = x` was rejected on a
  problem that granted x ≥ 0, from a "counterexample" at x = −5 that the problem
  had ruled out. Granted assumptions — "x > 0", "a, b positive", "n integer",
  "t >= 0" — now give the symbols those properties, and the probe draws its
  random points only from where they allow.
- `x^2` was read as exclusive-or, and `sum(…)` did not parse.

**Assumptions narrow, they do not excuse.** With x and y positive,
`(x + y)² = x² + y²` is still rejected, by a counterexample inside the allowed
domain. That case is a test.

**Every reading is stated in the result** — "read e as Euler's number; i as
√−1", "read x as nonnegative (from the problem's assumptions)" — because a
silent interpretation is how a check ends up disagreeing with the person who
wrote the claim, without either of them noticing.

## 1.94.0

**The codebase reader, reviewed on a real project.** Two defects found by
running it on MARE rather than reading its code:

**Imports were counted per imported name, not per module.** `from x import A, B`
records `x.A` and `x.B` — two strings, one module — and the deduplication ran
before resolving them. So the module map reported **mare.models as "imported by
130" in a project of 36 modules**, a number that could not be true and that went
unremarked, including by me. Deduplicated after resolving: MARE has 81
module-to-module imports, not 247, and mare.models is imported by 25.

**Calls to imported names were never drawn.** The file diagrams claim to show
every call that is certain, and a name bound by an import is as certain as one
defined in the file. `engine.py` calls 24 imported classes and functions
directly, and its diagram showed none of them. They are drawn now, in their own
column, and pressing one opens the module it lives in: `engine.py` shows 97
calls, 24 into other modules.

"Unresolved" now means what it says: calls through runtime variables. A call on
any imported module — `json.dumps` — goes somewhere known and is no longer
counted. `agents.py` still shows 25 calls through variables, which is true of it:
its providers are injected.

Also checked on the way, and fine: files in other encodings, and files that do
not parse.

## 1.93.0

**The wave equation is verified now, not reported as unverified.** Problems
second order in time get their own reference solver: displacement and velocity
marched together, central differences in space, RK4 in time, with the step
read off the equation's own wave speed so it satisfies the CFL condition for
whatever speed is written.

Checked against exact solutions before it was trusted as a referee:

```text
                     released from rest      struck from flat
wave speed 1         1.0e-5                  1.5e-5
wave speed 2         2.2e-5                  2.5e-5
```

**A starting velocity**, alongside the starting shape, on the physics page and
in the loss. A string released from rest and one struck into motion obey the
same equation and do entirely different things, so a second-order problem
needs both — and a network given only the shape is free to set the string
moving any way it likes.

**A wave preset**, which matched its reference at 0.54%. And the case that
proves the velocity term matters: a string struck from flat has zero starting
shape, so without the velocity "nothing ever moves" satisfies the equation, the
shape and the boundary exactly. With it, the network matched at 4.3% on a short
budget, peaking at 0.317 against the exact 1/π = 0.318.

Hard constraints still refuse second-order problems, saying why: the ansatz
fixes the starting shape and not the starting velocity.

## 1.92.0

**Can it learn without backpropagation?** Predictive coding (Rao & Ballard
1999; Whittington & Bogacz 2017), on the physics page and in `predictive.py`.
Each layer predicts the next; inference relaxes the hidden activity to lower
the total prediction error; each weight changes using only the activity below
it and the error above it. The implementation is written out by hand, and a
test checks the weight update never reaches for a global gradient.

Measured:

- **The energy falls at every relaxation step**, 2.34 → 1.33, never rising.
- **The local updates point where backpropagation's do** — cosine 0.997,
  0.993, 0.96 by layer after five steps — **and align worse with longer
  relaxation**, 0.79 at the last layer after a hundred. Against intuition, and
  consistent with the equivalence holding in the small-error regime rather
  than at equilibrium.
- **They are much shorter**: 7%, 32% and 72% of backpropagation's length, layer
  by layer, because the errors shrink on their way to the input.

That last point explained a puzzle. Pointing almost the same way, predictive
coding still trained four times worse at the same learning rate (0.146 against
0.034). At ten times the rate it reached 0.038 — nearly matching. One global
rate compensates unevenly, since the first layer's updates are fifteen times
shorter and the last's barely shorter at all.

It is not faster in software — each training step pays for the relaxation,
about twice backpropagation's time at five steps. Its interest is that every
update is local, which is what neuroscience and some hardware need.

## 1.91.0

**TensorTrainLinear** — a linear layer stored as a chain of small cores
(Novikov et al., *Tensorizing Neural Networks*, 2015), on the palette under
Dense. Parameters grow with the sum of the mode sizes rather than their
product. At full rank it reproduces any matrix (1.6e−14); below that, what
survives depends on the matrix having structure across its modes.

**Judged against the real rival.** Not the uncompressed layer, but ordinary
low-rank compression — a truncated SVD of the same matrix at a matched size. A
trained 256→64 layer on structured 16×16 inputs, compressed both ways, on two
seeds; test error of the whole model:

```text
parameters (of 16,384)     tensor train      truncated SVD
~300                       0.153 / 0.170     0.206 / 0.254
~700–960                   0.088 / 0.112     0.100 / 0.115
~1,300                     0.063 / 0.080     0.065 / 0.081
~1,600–1,700               0.047 / 0.057     0.037 / 0.040
~2,100–2,200               0.035 / 0.036     0.014 / 0.026
```

**The tensor train wins only under hard compression** — below about 1/16 of
the dense size. Above roughly 1,300 parameters, plain low-rank compression is
better and pulls away. The block's description says so, and a test pins both
sides of the crossover.

It saves parameters, not arithmetic: the forward pass rebuilds the full matrix.

## 1.90.0

**EquivariantLayer** — E(n)-equivariant message passing (Satorras, Hoogeboom &
Welling, ICML 2021), on the palette under Graphs. Input is a set of points,
`[N, coords + features]`. Messages see only features and squared distances;
coordinates move only along differences between points; sums ignore order. So
rotating, reflecting or translating the input moves the output coordinates the
same way and leaves the features alone, and relabelling the points relabels the
output — exactly, for any weights.

**Checked on an untrained layer, in double precision**, across random
rotations, reflections, translations and relabellings: largest errors 8.9e−16,
1.3e−15 and 6.7e−16. Reflections are in the test on purpose — E(n) includes
them, and checking rotations alone would be a weaker claim.

**What it buys, measured** on the energy of five particles joined by springs,
error relative to the target's variance:

```text
training examples     plain network     equivariant
       64              0.635             0.0001
      512              0.041             < 0.0001
answer drift when the same input is rotated:   plain 8.5    equivariant 2e−6
parameters:                                    plain 18,689 equivariant 11,843
```

**A qualifier that belongs beside those numbers.** The target is a sum of
functions of pairwise distances — exactly the shape of what this layer
computes — so it is close to a best case. The rotation result is general; the
size of the accuracy gap is specific to this task, and real molecular data
will be less tidy.

## 1.89.0

**CoupledHamiltonian — subsystems joined so that together they can only lose
energy.** On the palette under Numerical. Each subsystem has its own energy,
there is an optional interaction term, a learned coupling A − Aᵀ that is
skew-symmetric by construction, and a non-negative friction per subsystem:
dz/dt = (J − R)∇H, so dH/dt ≤ 0 for any weights. Tested on untrained layers
with deliberately arbitrary couplings and frictions, three seeds, never once
gaining energy.

**What this is not, measured.** Wiring port-Hamiltonian blocks together on the
canvas itself would need edges that carry power both ways; the canvas's edges
carry data one way, so the composition lives inside one block.

And on two pendulums joined by a spring, with friction on only one, it did not
beat a plain network once both were trained properly:

```text
                         1,500 steps        3,000 steps (two seeds)
path error   plain       0.380              0.055, 0.027
             coupled     0.145              0.122, 0.179
true energy rose         plain 11%          9%, 15%
                         coupled 31%        27%, 27%
learned friction         [0.034, 0.079]     [0.038, 0.077], [0.017, 0.107]
                                            true [0, 0.1]
```

The early accuracy "win" was the plain network being undertrained. The friction
landed in the right order but leaked into the frictionless pendulum, unlike the
single pendulum, where it was recovered to four places — a friction coefficient
only means something relative to the scale of the learned energy, and an
interaction term spanning both subsystems leaves that scale less pinned down.
The true energy rose more often because the guarantee covers the learned
energy, which an interaction term lets drift from the true one.

So the block is shipped for its guarantee, not for accuracy, and nothing in the
app claims otherwise.

## 1.88.0

**Your own tanks.** A card on the physics page that takes three exports — tank
gauge readings, gallons sold by hour, deliveries — and analyses them.

**The mapping comes first.** Export formats differ by gauge and by method, so
columns are recognised by name and the page shows exactly which header was read
as what, before any number. A guessed column would make everything after it
meaningless. If a column is not recognised, the error lists the headers it
found and the names it would accept, because the fix is renaming a column in
the file. Volumes that are already temperature-compensated are recognised and
not compensated twice.

**Three things, careful about which is evidence:**

- **Where the station sits**: overnight sales as a share of the average hour,
  measured from your own sales — the number the simulator said decides which
  method works.
- **An estimate per tank per 30-day window**, by the overnight and hourly
  methods. An estimate, not a verdict: a window marked *needs a look* may be a
  leak, a chart error, a drifting meter or a delivery missing from the records.
- **The spike-in test**: a leak of known size subtracted from your real
  readings, then looked for — detection against your tanks' real noise.

**Caught before it shipped:** the spike-in first reported how much of the
injected leak was "recovered". The overnight estimator is linear in the
readings, so that figure is always exactly 100% and measures nothing. It now
reports only whether the leak would have crossed the threshold.

Tested by writing a simulated month — whose leak is known — out as a gauge and
a till would export it, and reading it back: the estimate matches the direct
calculation to within 0.005 gal/h. Hours missing from the gauge are filled from
their neighbours and counted, never read as fuel lost.

## 1.87.0

**Leak detection at a 24-hour station.** The overnight method depends on a
quiet night, and a 24-hour station has a quieter night rather than an empty
one. So the simulator takes the overnight sales level as a setting, and every
method was measured across it (150 tank-months per leak rate, 400 at the edge):

```text
overnight sales, as a share of the average hour        8%      25%      45%
overnight balance        false alarms / caught       2.7/98.7  2.7/98.7  6.8/97.0
hourly balance           false alarms / caught       3.3/97.3  6.0/95.3  12/90
whole-month regression   false alarms                79%       79%       81%
```

**The hourly balance** is new: each hour's unexplained loss is the leak plus a
meter error proportional to that hour's sales, so regressing hourly losses on
hourly sales gives the meter as the slope and the leak as the intercept. It
needs no quiet hours, and met the standard at 8%; from 25% up it was marginal.

**Correcting the night for the meter did not help** — 8.0% false alarms against
6.8% without it. The daytime meter estimate added more noise than the bias it
removed.

**At a busy night, the tank chart is the limit.** With 45% overnight sales the
level falls about 75 gallons a night, enough for the chart's level-dependent
error to matter. Removing the chart error took the false alarms from 6.8% to
4.2%, which meets the standard. That gives a learned chart correction a
legitimate job — fitted from deliveries, each one a known volume across a known
span of levels, rather than from one month's balance, which cannot tell a chart
error from a leak.

## 1.86.0

**Can it find a leak?** A fuel tank simulator and three leak detectors, judged
the way 40 CFR 280.43(h) judges a statistical inventory reconciliation method:
at 0.2 gal/h, detect at least 95% of leaks with no more than 5% false alarms,
threshold at half that rate. On the physics page, and in `wetstock.py`.

Measured on simulated tank-months with leaks of known size:

```text
                          false alarms   caught at 0.2   smallest detectable
overnight balance          2.8%           98.5%           0.15 gal/h   (400 months)
whole-month regression     80%            65%             1.7 gal/h    (40 months)
  + neural chart correction 82%           65%             1.7 gal/h
plain neural network       92%            48%             23 gal/h
```

**What decided it was physics, not a network.** Within a delivery cycle, a
leak, a dispenser meter error and a level-dependent chart error all grow
together, so a regression over the whole month cannot pull them apart. A leak
does not stop at night; sales almost do. Reading the balance only across each
night's quiet stretch removes the meter and the chart from the question, and
puts the gauge's noise in twice a night rather than every hour. That is the
idea behind continuous in-tank leak detection, and it met the standard here
with both confidence intervals clear of the limits.

**The negative results are kept, because they are the useful part.** Adding a
network to correct the tank chart made no difference — the confound was the
meter, not the chart. A plain network, with the same inputs and no
conservation law, could not produce a usable leak rate at all.

**Two bugs shaped the result and are pinned by tests.** The book inventory
lagged the gauge by one hour, so every delivery appeared as a 6,000-gallon
spike; and with every day's sales alike, cumulative sales were collinear with
time, so classical SIR estimated −7.6 gal/h for a 0.2 leak. Real days differ;
the simulator now has weekday and day-to-day variation.

This is a simulator with my assumptions, and the page says so. Certified
methods are third-party evaluated against standard procedures, and the only
test that settles anything is real gauge data.

## 1.85.1

**Two ready-made physics designs**, so trying the Equation layer and the
HamiltonianField takes three clicks rather than a recipe:

- **PendulumHamiltonian** — Input [2] → HamiltonianField (flow, t_end 0.1) →
  Output (regression). 1,185 parameters.
- **PendulumEquation** — Input [2] → Equation `x + 0.1·W₂ tanh(W₁x + b₁)` →
  Output (regression). 160 parameters.

Both resolve, generate code and train on *Pendulum trajectories (physics)*.
They are delivered to every account on its next visit, existing ones included,
because examples are offered per design rather than once overall.

## 1.85.0

**The Equation layer: write a layer as its mathematics.** On the palette under
Custom. Declare parameters and write the forward pass:

```text
parameters   W: [16, in]; b: [16]; gamma: [1] = 1.0
forward      tanh(W @ x + b) * sigmoid(gamma * (W @ x)) - 0.5 * x**2
```

and the Maths tab shows `y = tanh(Wx + b) ⊙ σ(γ ⊙ Wx) − 0.5x²`. The code, the
rendered equation, the output shape and the parameter count all derive from one
syntax tree, so they cannot disagree — edit the expression and every one of
them changes. The shape comes from running it, so a mismatch shows on the node
as you type; the count is checked against torch like every other layer.

The language is deliberately small: arithmetic, `@` for a matrix product,
eleven functions, x, your parameters and π. Anything else is refused by name —
`__import__('os')` is refused, not run — because an expression the printer
cannot render faithfully would make the equation a lie, and the canvas should
not be a place where arbitrary code runs.

**Physics datasets in the Train panel: pendulum, and damped pendulum.** A
physics model now goes from canvas to trained without leaving the app. The
dataset reads the question from the design — a HamiltonianField in flow mode is
given the state `t_end` later, in field mode the derivative — because targets
at any other step would train the model on a different question from the one
it answers, and it would simply fail to fit. The run's notes say which question
was asked and where the step came from.

Trained through the real Train endpoint for four epochs:

```text
Input → HamiltonianField (flow) → Output     2.9e-6 → 4.6e-7
Input → Equation (residual step) → Output    1.4e-5 → 2.3e-6
```

**Fixed: losses below 5×10⁻⁶ displayed as 0.0.** They were rounded to five
decimal places, and a next-step pendulum prediction lives exactly there — every
number in that table read 0.0, which looks like either a perfect model or a
broken metric. Losses are rounded to significant figures now, everywhere.

## 1.84.0

**Attention is a memory** — the modern Hopfield network (Ramsauer et al.,
*Hopfield Networks is All You Need*, ICLR 2021), measured on the physics page
and taught beside every attention layer.

A modern Hopfield network stores patterns as the columns of X and has an
energy that its update, ξ ← X softmax(βXᵀξ), can only lower. That update is
attention with keys and values X and β = 1/√d. Three consequences, measured
with 32 patterns in 64 dimensions:

```text
Hopfield update against attention     largest difference 6.7e-16
energy over twelve updates            never rose; 122.6 → 30.6 for one query
what β retrieves from a corrupted memory
    β = 0.02         27 patterns mixed     cosine 0.64
    β = 1/√64        1.1 patterns mixed    cosine 1.00
```

The last line is the interesting one: the transformer's own scaling sits just
past the point where averaging turns into retrieval. A head that averages is in
a metastable state of the memory, not doing something different in kind.

**The lesson** appears under Attention, SelfAttention, TransformerEncoder and
GPTStack in the Maths tab, after the dot product, softmax and attention lessons
it builds on. It lives in its own file, `lessons/physics.json`, and carries its
own attribution — so nothing written here is presented as ML Math Lab content,
and a test checks the two never mix. Its trap says plainly that a real
transformer projects queries, keys and values separately, so the equivalence is
exact in a learned space rather than over the raw tokens.

## 1.83.0

**HamiltonianField — a layer whose shape conserves energy.** On the palette under
Numerical. It learns one scalar, the energy H(q, p), and returns the motion that
energy implies: dq/dt = ∂H/∂p, dp/dt = −∂H/∂q (Greydanus et al., 2019). Along
that motion dH/dt is zero for any weights — conservation is a property of the
architecture, not something learned from data. Mode `field` returns the
derivative; mode `flow` integrates it with RK4.

**With dissipation on, it is port-Hamiltonian**: a learned friction γ ≥ 0 acts
on the momenta, so dH/dt = −γ|∂H/∂p|² — energy can fall and can never rise.

Measured on a pendulum, trained on six time units and rolled out to sixty:

```text
ideal      true energy drift      plain 4.87%    Hamiltonian 0.09%
           distance from path     plain 0.029    Hamiltonian 0.014
damped     learned friction       0.1000 (true 0.1)
           own energy rate        ≤ −1.9e−8 everywhere probed
           true energy rose on    plain 11%      Hamiltonian 4.4% of steps
```

The learned friction recovering the physical coefficient is the payoff a plain
network cannot offer: it has no parameter you could read.

**The limit of the guarantee, stated where it is shown.** What is conserved —
or kept from rising — is the network's *own* energy. The true energy behaves
only as well as the learned one matches it, which is why it still rose on 4.4%
of steps. The physics page says so beside the button, and a test requires that
sentence to be there.

The palette block and the experiment execute the same source text, and a test
checks that the generated code contains it verbatim — so the layer on the
canvas is the layer that was measured.

## 1.82.0

**From Moseley's thesis, chapter 6: FBPINNs and hard constraints.**
*Physics-informed machine learning: from concepts to real-world applications*,
DPhil, Oxford, 2022.

**The motivating experiment, reproduced (§6.3, §6.5.2).** du/dx = cos(ωx),
u(0) = 0, exact solution sin(ωx)/ω. The parameter counts match the thesis's
own — 321 for a 2×16 PINN, 9,630 for thirty 2×16 subdomains — and so does the
result, measured against the exact solution at ω = 15 and 8,000 steps each:

```text
PINN 2×16              321 parameters    160%  error
PINN 5×128          66,433 parameters     65%
FBPINN 30 × (2×16)   9,630 parameters      0.26%
```

Seven times fewer parameters than the large PINN, and 250 times more accurate.
It runs from the physics page as *Does it scale with frequency?*, all three
models for the same number of steps.

**FBPINNs for u(x, t).** Subdomains in x and t, each with a small network
normalised to its own region and blended with sigmoid windows. Each network is
evaluated only where its window is not negligible, as in §6.4.4 — evaluating
every network everywhere gave the same answer three times slower.

**Hard constraints (§6.2.4, Lagaris 1998).** The initial and boundary
conditions are written into the solution, so they hold exactly — 0 and 10⁻¹⁴ —
and leave the loss along with the competition between terms.

The shape of the ansatz decides whether this helps, which the thesis argues and
the measurements confirm. My first version used linear factors,
t·(x−a)(b−x), and Burgers came out at **20%** — worse than soft constraints —
because the network spent its capacity undoing the ansatz near t = 0 and at the
walls. With tanh factors, which sit near 1 away from the boundary: **1.2%, 2.7%,
1.4%** on three seeds, against 2.4%, 5.0%, 1.3% for soft. Better on two of three
and more consistent — a modest gain on Burgers, stated as one.

Conditions that disagree at a corner have no smooth solution and are refused
rather than hard-coded; periodic boundaries need a different construction and
say so.

## 1.81.2

**Fixed: scout errands were being committed to the public repository.**

`.gitignore` was written before scouts, the workbench and physics training
existed, and was never updated when they arrived. An account that adopts the
legacy layout keeps its workspace in the project folder itself — so every scout
errand, workbench problem and physics run landed beside the source, and
`git add` took them. Worse, `codebases/` — where *Read a codebase* unpacks an
uploaded archive — was uncovered too, so somebody else's source code could have
been published under this repository.

All four are ignored now. The test that guards it does not keep a list, because
a list is what went stale: it reads the source for every folder the app writes
into and requires the ignore file to cover each one. Checked against the old
ignore file, it fails naming `codebases` and `scouts`.

Files already committed stay in the history until removed; the release notes
say how.

## 1.81.1

**Twenty failures, one cause: the tests were run outside the virtual
environment.** fastapi, torch, numpy and sympy were all missing because the
interpreter was the system one. The suite now notices that before running
anything, says which interpreter it is, finds the project's `.venv` if it has
the packages, and stops with:

```text
This is /usr/bin/python3, which does not have the app's packages installed.
They are installed for .../new_dnn/.venv/bin/python3.
The project's virtual environment is not active: run `source .venv/bin/activate` first.
```

**`doctor.py` could not have found it either.** It searched `PATH` and the base
interpreter, and an unactivated venv's Python is on neither — so the commonest
case of all, a fresh terminal, slipped past the tool written for it. It looks in
the project's `.venv`, `venv` and `env` first now.

**And one genuine omission, which the investigation turned up: `sympy` was never
in `requirements.txt`.** The workbench and physics training both import it. It
has worked only because torch depends on it — a transitive dependency I never
declared, which a future torch could drop. It is listed now, as is numpy, and
the doctor says what each one gates: without numpy the implicit-equilibrium
layers do not load, which is the `implicit.py` failure at the top of that run.

## 1.81.0

**Physics-informed training** — a network learns u(x, t) by being penalised
wherever it breaks an equation, its initial condition or its boundary, with
every derivative taken by autograd with respect to the network's *inputs*.

That last part is why this is a new training mode rather than a new layer. The
ordinary loss here is built from outputs and targets only; a PINN's loss
differentiates the output with respect to x and t, and samples points from a
domain rather than reading a dataset.

Write the equation as residual = 0 — `u_t + u*u_x - 0.01/pi*u_xx` — with the
same parser the workbench uses. Initial condition, fixed or periodic boundary,
network size, Adam then L-BFGS, and optionally the design on the canvas as the
network, if it maps two inputs to one output.

**A falling loss is not evidence that the equation was solved.** So every run is
compared with the same problem solved by finite differences, and the verdict
comes from that comparison. The referee was checked before it was trusted:
5×10⁻⁶ from the exact heat solution, 4×10⁻⁴ from exact advection, and the
Burgers shock forms at x ≈ 0.002. A wave equation gets no reference and is
reported as unverified rather than compared with nothing.

Measured on the three presets:

```text
heat          matched   0.8%
Burgers       matched   2.4%, 5.0%, 1.3% on three seeds
convection    failed    84%, residual 1e-3
```

The convection case is the documented failure (Krishnapriyan et al., 2021): the
residual falls to 10⁻³ — the equation looks solved — while the answer is 84%
wrong, because a nearly flat function satisfies every transport equation. The
verdict names it, and it is keyed to the residual term, because keying it to the
total missed exactly this case: the boundary term kept the total high.

**What Burgers actually needed, measured rather than assumed.** I expected
float64 to rescue L-BFGS on the shock; it did not — float32 ran 1,652 L-BFGS
evaluations without stalling, and float64 did worse. What worked was depth and
adaptive refinement *together*: eight layers of 20 with points added where the
residual is worst reached 2.4%. The same network without refinement: 31%. Four
layers of 32 with refinement: 20%. Neither ingredient is enough alone, and the
preset notes say so.

Each loss term is drawn on its own line, because a boundary condition the
network is ignoring is exactly what a single loss curve hides. A ReLU network is
caught by measuring its second derivative — exactly zero, so a diffusion term
would contribute nothing — and the run says so.

## 1.80.3

**The panels live in `#mainRow`.** Not the shell, not the page — both of which I
stacked in turn, across two versions, without once opening the markup to check.

The nesting is shell → page → mainRow → palette, canvas, inspector. Stacking
the shell rearranged the rail and the page, which were already stacked.
Stacking the page rearranged its three rows, which were already stacked. Both
changed nothing visible, and both times the rule was present and looked right.

`#mainRow` is stacked now, so the canvas sits above the panels.

**The test no longer takes my word for which element it is.** It walks the
markup outwards from the palette, finds the nearest enclosing element with an
id, and requires that one to be stacked — reporting it by name when it is not.
Checked against the broken version: it fails with *"the panels live in
#mainRow, and the mobile layout does not stack it"*, which is the sentence I
needed two versions ago.

Two versions of the same mistake, both avoidable by reading the markup first.

## 1.80.2

**Fixed: the mobile layout never stacked, because I stacked the wrong element.**

`.shell` holds the rail and the page. The panels are children of the **page**.
So the rule that was supposed to put the canvas above the panels applied to a
container with two children that were already stacked, and did nothing — the
palette and the panel stayed side by side, each about half the width, and the
canvas was squeezed out of sight entirely.

Everything else in the mobile block worked, which is what made it convincing:
the hamburger appeared, the rail became a drawer, the grids collapsed. One
selector was wrong and the most visible thing on the page went missing.

Two fixes:

- **The page is what stacks now**, and the canvas is ordered first with 56vh
  reserved.
- **The panels are capped at 46vh and scroll within themselves.** Without that
  the palette runs to its full content height — sixty layer types — and pushes
  the canvas below the fold even once the stacking works.

The test for this reads the markup to find which element actually encloses the
panels, rather than trusting the selector I wrote. Checking the rule exists
would have passed on the broken version.

## 1.80.1

**The panel strips did not work on a phone**, which is worth admitting rather
than answering "yes" to.

They arrived in 1.79.0, after the mobile layout in 1.78.0, and the two had never
met. The mobile rule sets `width: auto !important` on a panel, which beats
`.panel.folded{width:0}` — so on a phone a folded panel did not fold at all, and
the strip was a 26px column of sideways text sitting in a stacked layout.

Folding is a width when the panels sit beside each other and a height when they
are stacked, and only the first had been said. Now both are: a folded panel
collapses to nothing, and the strip becomes a bar across the top of where the
panel was, with its label the right way up and its chevron pointing down.

**The toolbar is trimmed too.** Fifteen buttons wrapped to three rows over a
canvas that is already only half the screen. Snapping, grid weight, wire
routing, tidy and the minimap are hidden below 880px — they are adjustments you
make while arranging a design with a mouse, and the stacked layout ignores
docking anyway. Zoom, fit, home, undo, redo, find and pan stay.

## 1.80.0

**The layer palette can no longer be docked under the canvas**, and anyone
already saved there is moved back to the side on the next load.

You are right that it does not work there. The palette is a vertical list of
layer types with a filter box; underneath the canvas it becomes a wide strip
with one item per row, and the filter runs the width of the screen. Offering
the option was the mistake, not choosing it — so it is gone, and only left and
right remain.

The inspector keeps its bottom dock, where a wide Code or Train panel is the
right shape.

**The migration matters as much as the removal.** Somebody already docked at
the bottom could not reach a usable control to change it, and the preference is
restored on every visit — so removing the button alone would have left them
exactly where they were. A saved `bottom` palette now loads as `left`, with the
sizes and the folded state untouched.

Between this and the strip in 1.79.0, the panel behaves the way it was asked
to: on the side, collapsible, and with something left to click when it is
collapsed.

## 1.79.1

**Your desktop layout can be put back: the reset control in the canvas
toolbar**, beside the zoom buttons.

What the screenshot showed was a saved layout, not a regression from the mobile
work — the palette docked to the bottom and the inspector hidden. I checked
before answering: every rule added for small screens sits inside its media
query, and a test now asserts that, because a desktop regression caused by a
phone stylesheet is exactly the failure worth pinning.

But the layout being *saved* is what made it feel permanent. Docking the palette
to the bottom is two drags to reach, the preference is restored on every visit,
and there was no way back — a layout that can be dragged into a state with no
reset is a trap, and that part is mine.

The reset restores the docking, the sizes and the folded state together, and
writes it to the server, so a reload does not bring the old one back.

## 1.79.0

**Fixed: a folded panel could not be unfolded.**

It removed itself with `display: none`, which took its own unfold button away
with it. After that the only way back was the rail — and the rail opens a *tab*,
not the panel, so if the panel was closed the rail appeared to do nothing. That
is what "stuck in one frame, doesn't respond to the collapsing arrow" was: the
control vanished at exactly the moment it was needed.

**Each panel now folds to a strip**, on its own side, labelled *Layers* or
*Panel*, with a chevron pointing the way it will open. The strip is always
there, it is the control, and clicking it brings the panel back. The fold
button's tooltip says which way it will go rather than always saying "hide".

**And folding is instant now.** It was calling `render()`, redrawing every node
and edge of the design on each toggle — on a large network that is the whole
canvas twice per click, which is exactly the slowness you were feeling. The
canvas does not change when a panel folds; only how much of it you can see. The
width animates, the SVG scales itself, and the minimap catches up one frame
later. Verified: zero canvas redraws caused by folding.

## 1.78.0

**It works on a phone.**

This is laid out as a desktop tool — a rail, a canvas, two docked panels — and
none of that survives a small screen unchanged. Rather than rebuild it, the
shell folds: the rail becomes a drawer that closes on navigating, the panels
become full-width sheets beneath the canvas, every multi-column grid collapses
to one, wide tables scroll rather than squeeze, and the assistant becomes a
sheet instead of a 620px window.

That could only be a stylesheet because the canvas was already pointer-driven
rather than mouse-driven, with `touch-action: none` — so dragging nodes, drawing
edges and panning all worked by touch without a line of change. There is a test
now forbidding a mouse-only listener from creeping back in, since it would fail
silently on a phone and work perfectly on the machine of whoever added it.

**Except zoom, which did not work at all.** It was bound to the wheel alone, so
a phone could pan around a network and never see more of it than it started
with. Pinch is implemented by tracking two pointers rather than by gesture
events, which Safari has and nothing else does. Verified in isolation: spreading
zooms in, pinching zooms out, one finger does nothing, and a mouse is not a
pinch.

Tap targets are 38px on small screens, which is the part that makes the
difference between usable and technically working.

## 1.77.0

**Briefings, written for somebody who can read mathematics.** State a problem
the workbench recognises and it produces the dossier: the statement with its
quantifiers, what it stands on, and what has been tried with the reason each
attempt failed.

Six so far — Poincaré, Riemann, Navier–Stokes, P vs NP, Collatz, Fermat.

The failed attempts are the expensive half. The literature records what worked;
the folklore records what did not, and a newcomer rediscovers it slowly. Each
one is named with its result:

- **P vs NP** — relativization (Baker–Gill–Solovay 1975), natural proofs
  (Razborov–Rudich 1994), algebrization (Aaronson–Wigderson 2008). Three
  barriers, each ruling out a style of argument, and any proof must evade all
  three.
- **Poincaré** — Whitehead's 1934 announcement and his own counterexample to
  it, the Whitehead manifold: contractible does not imply standard, which is
  the whole difficulty in miniature. Surgery theory stops at n ≥ 5 because the
  Whitney trick needs 2 + 2 < n.
- **Navier–Stokes** — Tao's 2016 averaged equation blows up while obeying the
  same energy identity and scaling, so energy methods alone cannot succeed.
  That is a theorem about the method, not a difficulty.

**Poincaré is reported as solved**, because it is, and the method that closed
it is the interesting part: Ricci flow with surgery, the W-entropy, κ-non
collapsing. The smooth four-dimensional case is flagged separately as the one
still open.

**Where machine learning stands is stated per problem, including the
negatives.** For P vs NP: nothing. For Poincaré: the difficulty was analytic
control of a geometric flow near singularities, and claiming ML addresses that
would be selling something. For Navier–Stokes it is honestly plausible —
searching initial data for blow-up has a computable objective — and for Collatz
it is not absurd. Davies et al. (Nature 2021) is cited as the real shape of a
contribution: machine-generated conjecture, human proof.

The lineage draws as a timeline, each result arriving in turn.

## 1.76.0

**The workbench teaches the method, by checking it against what you did.**

The method is not a secret. Pólya wrote most of it down; working
mathematicians have described the rest at length. It is the same short list
every time and almost nobody follows it, because under pressure everyone skips
to the part they enjoy — attacking the general case head-on.

So this does not recite the list. It reads the problem as it stands and says
which moves have been made and which were skipped:

- **State it so precisely that you could be wrong** — done when the statement
  and its granted hypotheses are both written.
- **Get your hands dirty before you theorise** — small cases, as claims.
- **Try to break it first** — done when every identity has been attacked
  numerically. *"0 of 1 identities have been attacked."*
- **Find the simplest case you cannot do.**
- **Prove something weaker, on purpose** — and put the extra hypothesis on the
  granted list, because it stops being smuggling the moment it is written down.
- **Find out why other attempts failed** — done when the literature has been
  searched from this page.
- **Write down what did not work, and why** — the reason matters more than the
  approach.
- **Check what you assumed while you were not looking** — done when no claim
  uses a hypothesis the problem never granted.

**Every one of those is a test over the problem's own contents.** "Five claims
and none tested against an example" is advice; "always test examples" is a
poster. A step nobody can check is a step everybody claims, so none of these
can be satisfied by agreeing with it.

The order is not decoration either — examples before theory, disproof before
proof — and the panel names the earliest skipped move as the next thing to do.

## 1.75.0

Two pieces of the collaborator, both of which can be done properly rather than
gestured at.

**Hunt a counterexample.** Simplification failing to reach zero does not prove
an identity false — it may be beyond sympy, or true only under conditions
nobody wrote down. So a claim can now be attacked numerically: random rational
points until one of them breaks it.

```text
(x + y)**2 = x**2 + y**2    false at x = -33, y = -4/3
sqrt(x**2) = x              false at x = -26/9
sin(x)**2 + cos(x)**2 = 1   held at 300 points
```

The second is the useful one: true for x ≥ 0 and the probe finds the missing
condition rather than the mistake. **The asymmetry is respected everywhere.** A
counterexample sets the claim to rejected. Surviving four hundred points sets
nothing, and says so: *"that is not a proof — it is a reason to keep going."*
Most attempts at a hard problem die on a counterexample, and finding it in a
second is a kindness.

**What has been written about this, including the failures.** Two searches from
the problem statement: the problem as stated, and the problem beside the
language people use when something did not work — counterexample, obstruction,
no-go. A failed approach written down is worth more to somebody starting than
another survey, and it is the one nobody thinks to search for.

Not built, and worth saying rather than implying: **Lean checking** needs a Lean
toolchain and a real project — MARE already has that boundary and it should live
there, not be faked here. Nor is there simulation or animation yet.

## 1.74.1

**Fixed: an empty problem was told it "holds together".**

A problem with no claims has no fatal objections, and the verdict was computed
from exactly that — so stating the Poincaré conjecture and adding nothing earned
a green badge and the sentence *"Nothing structural is wrong."* Both were true
and both were useless: an empty argument has no faults for the same reason an
empty page has no spelling mistakes.

That is the precise flattery the workbench exists to refuse, shipped in its
first version, which is worth saying plainly.

There are four states now, not two:

- **nothing stated yet** — no claims, so nothing to check;
- **does not hold together** — a fatal objection stands;
- **no contradiction, nothing closed** — the critics have nothing left to say
  and no claim is closed, which is where honest work usually sits;
- **a root claim is closed** — verified with everything beneath it verified,
  which says the structure is sound and nothing about whether the steps are
  true. Only the symbolic checks speak to truth.

## 1.74.0

**The workbench** — for an argument too long to hold in your head.

It will not prove anything for you, and it says so on the page. What defeats
people on hard problems is rarely a missing idea; it is losing track of which of
forty steps were checked, which were assumed, which quietly added a hypothesis,
and which were tried last month and failed for a reason nobody wrote down. That
is bookkeeping, and bookkeeping is the one part of this a program does
perfectly.

It holds the problem stated once with its assumptions fixed, claims small enough
to be separately true or false, the evidence for each, a dependency graph, and
the dead ends.

**The critics are deterministic and cannot be flattered.** They have no view on
whether the mathematics is interesting. They report:

- a claim marked verified with no evidence recorded — *agreement is not
  verification*;
- a claim resting on one that was rejected;
- a claim more certain than what it stands on;
- an assumption the problem statement never granted, which makes the result
  about a different problem;
- a circular dependency;
- an identity written down and never run.

**One kind of evidence here is not an opinion.** An identity written as
`lhs = rhs` is checked with sympy, and the check sets the status — not the
person who wrote the claim. `diff(w0/(1+t*w0), t) = -(w0/(1+t*w0))**2`
simplifies to zero and the claim becomes verified; a false one becomes rejected
with the residual shown.

Problems are kept in the signed-in account's workspace, beside its designs,
runs and scout errands.

This follows the model of MARE, which is a fuller engine for the same job —
branches, adversarial review, literature provenance, a Lean formalization gate.
Its central rule is the one that matters here too, and it is MARE's sentence:
**agreement is not verification**.

## 1.73.0

**The Maths panel is read in three passes now**, taking the shape the ML Math
Lab uses — which is better than the one it had, and the reason is that it is
organised around what a reader wants rather than around what the data happens
to be.

**The equation card** sits at the top: the equation large, with this network's
own result beside it. That pairing is the entire reason to read a panel instead
of a textbook, and it was previously four scrolls apart.

**Three tabs.**

- **Understand** — the notation, each symbol collapsed until asked for. Somebody
  who knows what W is should not scroll past four rows explaining it, and
  somebody who does not should be one click from the answer. Then why it
  matters, then the lessons that explain it.
- **Derive** — the numbers worked through with your shapes, then the
  curriculum's derivation step by step, and the mistake people make.
- **Code** — the line this design actually generates for this layer, and the
  curriculum's worked example.

Each tab says when it has nothing rather than being blank.

Found while building it: the Code tab asked the per-node entry for `.line`,
which does not exist — the fields are `init` and `call`. It would have shown an
empty tab and looked like there was no code for any layer.

## 1.72.0

**The ML Math Lab curriculum, integrated rather than bolted on.**

Eighteen lessons — each with the problem it answers, why the answer is what it
is, a derivation in steps, a worked example, code, a deeper note, the mistake
people make, and a question to check yourself on.

They are not a separate section, because that would be a second application
living inside the first. **A lesson appears beside the layer it explains**, in
the Maths tab you are already in: *Linear transformation* under `Linear`,
*Convolution* under `Conv2d`, and `Attention` offers *Dot product*, *Softmax*
and *Scaled dot-product attention* in that order.

What makes this worth having rather than merely nice: **both equations are on
the same screen**. The lesson's, and the one `mathbook` says this layer computes
with your shapes. They were written independently about the same object, so if
they ever disagree that is the most useful thing on the panel.

- **Prerequisites give a reading order.** Attention asks for input → dot →
  linear → sigmoid → softmax, walked from the curriculum's own declarations.
- **The check-yourself question works**, and a wrong answer shows the lesson's
  own note on the usual mistake.
- **Layers that do this** is clickable: place one on the canvas from inside the
  lesson.
- **Four lessons name no layer, on purpose.** The chain rule, gradient descent
  and Bellman optimality are about training rather than structure, and
  attaching them to a layer would be tidy and wrong. A test requires that.

Every lesson-to-layer pairing is written down rather than guessed, and checked:
every lesson is accounted for, and every layer a lesson names exists.

## 1.71.1

**Where scout results are saved: your account's workspace**, beside its designs
and run history, resolved the same way. They already persisted — under *already
sent out* on the Scouts page — but into the machine's folder rather than
anyone's in particular, so two accounts shared one list.

The catch, and it would have been silent: a scout runs in a thread, and the
signed-in account lives in a ContextVar that a thread cannot see. Asking for it
inside the worker files every errand into the machine's folder and looks like it
worked. It is resolved when the errand starts, while the request is still
around — the same fix run history already carries, for the same reason.

**Fixed: the banner contradicted the cards under it.** Your screenshot shows
*"Nothing here can go on the canvas"* directly above two `ResidualBlock` cards
with **Open on the canvas** buttons. The counter knew about drafted designs and
scanned repositories and had never been told about imported classes, so it
counted zero while the cards counted two. Every kind that can produce a button
is now counted, and a test lists them so the next kind cannot be forgotten.

## 1.71.0

**The agent, which 1.70.0 was not.** Last version put the config-working-out
into a button in the Import dialog. That is the right shape when you already
know which class you want, and the wrong one for a repository you have never
seen — forty classes, each unreachable for a different reason, and no way to
find the two that are not without pressing forty buttons.

**Scouts &rarr; "Work out how to import a repository"** does the whole thing.
Give it `google-research/timesfm` or a folder path and it fetches, finds every
`nn.Module`, works out the arguments for each — reading the repository's own
config classes where there is one — imports with that plan, and reports the
result. Cheapest first: no arguments, then a plain number, then a config.

On timesfm, 14 classes deep:

```text
YES  ResidualBlock        7 layers, 24,864 parameters, matching torch
                          with 128, 32, 128
 no  RMSNorm              6 layers, 0 parameters but torch says 128
 no  MultiHeadAttention   the plan did not import
 no  (nine more)          written in Flax
```

Every card carries the argument and the Setup block that was used, so a
success can be repeated by hand and a failure can be argued with. The ones that
work open on the canvas in one press.

`RMSNorm` is the interesting failure: the plan was right and the import
succeeded, but the traced graph has no parameters where the class has 128 — its
learnable scale is lost in tracing. That is not a working import and is not
reported as one.

## 1.70.0

**"Work it out" — the dialog writes the Setup block itself.**

A class wanting a config is not out of reach. The config is usually a dataclass
in the same repository with typed fields, and all of that can be read: the
annotation on the constructor argument names the class, the class names its
fields, the fields carry types, defaults and `Literal` options. What cannot be
read is what the author meant by the values.

So each row that needs an argument now has a **Work it out** button. It reads
the annotations, finds the config, writes the import and the constructor call
into Setup, fills the argument box — **and then imports with it before offering
it.** A plan that does not import comes back as a failure with the reason, not
as advice.

On `google-research/timesfm`:

```text
ResidualBlock          from timesfm.configs import ResidualBlockConfig
                       config_cfg = ResidualBlockConfig(input_dims=128,
                           hidden_dims=32, output_dims=128, use_bias=True,
                           activation='relu')
                       -> 7 layers, 24,864 parameters, matching torch

RandomFourierFeatures  -> 14 layers, 20,640 parameters
RMSNorm                -> 128, no Setup needed
Transformer            -> the plan built, but the class cannot be traced
ResidualBlock (flax)   -> the plan built, but Flax will not import
```

Values come from the same name-based guessing the argument boxes use, so
`input_dims` takes your input width and `hidden_dims` takes 32. A `Literal`
gives its own first option. A field nothing is known about — a tokenizer, a
model — stops the whole plan rather than being filled in, because a config that
is half invented is worse than one never offered.

An existing Setup block is added to, never replaced.

Also fixed: the plural dimension names — `input_dims`, `output_dims`,
`model_dims`, `hidden_dims` — were unrecognised, so every one of them came out
as `1`.

## 1.69.1

**timesfm is JAX. No argument would ever have imported those classes.**

Nine of the forty classes in `google-research/timesfm` are `flax.nnx` modules.
This traces PyTorch with `torch.fx`, which follows PyTorch tensors — a Flax
module is a different object and no constructor argument changes that. The
dialog was offering an argument box and a **Try** button for all of them, which
is a promise it could not keep.

The scanner now reads each file's imports and says which framework it is written
against. Foreign classes get a reason in place of the box, and a line at the top
naming the framework and pointing at *Read a codebase*, where the source is
still readable.

The same repository ships **flax, torch and mlx** versions of the same classes
side by side, so `RMSNorm` appears three times — one blocked, two suggested.
That is the right answer and it is worth seeing.

**Two fixes to the suggestions themselves:**

- **`num_features`, `d_model`, `embedding_dims` and their relatives were not
  recognised at all**, so the boxes stayed blank on exactly the classes you were
  looking at.
- **A normalization's width is the last dimension of its input, not 32.**
  Guessing 32 produced *"the size of tensor a (224) must match tensor b (32)"* —
  a suggestion that is confidently wrong is worse than no suggestion.
  `RMSNorm(224)` imports where `RMSNorm(32)` did not.

## 1.69.0

**Maths → layers.** Feed it a textbook chapter, a paper or a PDF, and it says
which of the mathematics in it is already implemented by a layer here — with the
layer's own equation beside the passage.

The correspondence is checkable rather than rhetorical, which is the only reason
this is worth building. The application already stores the equation each layer
computes, so *"the book defines a matrix–vector product, and `Linear` computes
`y = W x + b`"* is a statement about two things that are both written down.

On a linear algebra text it matches eigenvalues and spectra to
`ImplicitEquilibrium`, convexity to the convex domain, the Banach fixed point
theorem to the implicit layers, and matrix products to `Linear`. On a statistics
chapter: expectation and variance to the normalization layers, KL divergence to
`Sampling`, Markov chains to `RBM` and message passing.

Four things it is careful about:

- **It discriminates.** A recipe matches nothing, which is checked.
- **Every match quotes the sentence that produced it**, so a wrong one takes a
  second to dismiss. The matching is by vocabulary and says so.
- **A concept no single layer implements says that.** The chain rule maps to no
  layer, because backpropagation is the whole graph — it would be easy and wrong
  to attribute it to one.
- **What your canvas uses and the document never mentions is listed.** Silence
  is not agreement, and a reader otherwise assumes it is.

**And the customising half.** Each match offers *Put one on the canvas*, which
places the layer and opens the Maths tab with its equation and your shapes, and
*What can be changed*, which lists the settings and what each does to the
equation above it.

## 1.68.0

**The codebase panel gains the canvas's views — three of the four, honestly.**

**Measures**, not Maths. The canvas has a Maths tab because a layer *has* an
equation. A Python function does not, and writing one would be inventing
something. What a function does have is structure that can be counted, so it is
counted: paths through it, nesting depth, length, arguments, exits. On MARE's
`engine.py`:

```text
ResearchEngine.prepare_next_round   24 paths   86 lines   3 deep
ResearchEngine.enrich_literature    19 paths   43 lines   4 deep
ResearchEngine.adversarial_review   18 paths   53 lines   5 deep
```

Paths is one plus every decision — each `if`, loop, `except`, comprehension and
`and`. The panel says explicitly that this counts cases to hold in mind and not
quality: a long dispatch table scores badly and reads fine.

**Walkthrough**, replayed rather than inferred. The canvas can walk an example
through a network because the wiring fixes the order. In code it does not —
which function runs next depends on the data — so this replays a recorded run,
step by step, with the depth of the descent preserved. Without a run it says why
it has nothing to show rather than inventing a plausible path. The tracer now
records call order and nesting, not only counts.

**Notes**, which is the Assistant's job here. Grounded in what was counted:
which function has the most paths and why that matters, how many modules import
this one, how many it reaches into, functions nested five deep, undocumented
functions. On `engine.py` it reports 10 modules importing it, 13 reached, and
names the three functions nested five deep. Every line ends with the reminder
that it counted rather than judged.

**Story** is not there, and should not be: the canvas's Story reads a batch
through the layers with the real numbers. The equivalent for code is the
walkthrough, and having both would be one idea wearing two names.

## 1.67.0

**The import dialog fills in what to pass.** The scout has worked this out for
its own imports since 1.61, and leaving a person to guess while the same
program can answer it was not a boundary worth keeping.

On `onnx/models`, scanned against a 3×224×224 input:

```text
ConvLayer            (in_channels, out_channels, kernel_size, stride)   3, 32, 3, 1
ResidualBlock        (channels)                                         3
UpsampleConvLayer    (in_channels, out_channels, kernel_size, stride)   3, 32, 3, 1
CombinedDecoder      (decoder, lm_head, config)                         left blank
SimplifiedT5Encoder  (encoder)                                          left blank
GenerativeT5         (encoder, decoder_with_lm_head, tokenizer)         left blank
```

All three filled ones import: 896, 168 and 896 parameters.

Three things about how it is presented:

- **The placeholder is the signature**, so a box you have to fill yourself says
  what it wants rather than "what to pass".
- **A filled box is marked as a suggestion to check**, not an answer. It is
  inferred from parameter names and your input shape, and a name can lie.
- **A box that cannot be inferred stays empty and says why.** A tokenizer or a
  config is a structural decision; filling it with something plausible would
  produce a model that builds and means nothing.

## 1.66.1

**Fixed: clicking a module on the map did nothing.** My own dragging broke it.
Capturing the pointer makes the SVG the target of the click that follows, so
looking up which box was clicked always found the SVG and never a module. The
pressed node is remembered on the way down instead, and a press that never
moved counts as a click on the thing that was pressed.

**And the page is shaped like the canvas now**, which is what it should have
been from the start: **tree, drawing, panel**. Picking a module fills the panel
and draws its diagram on the stage — the drawing stays put and the panel
changes, exactly as the design canvas works.

The panel has three tabs:

- **module** — classes with bases, methods and docstrings; functions; and what
  it reaches into, each one clickable to jump there.
- **source** — the file itself.
- **run** — the tracing, which used to be buried under the diagram. It states
  what running does and does not protect against before offering the button.

Once a run has happened, the diagram marks in green every definition that was
actually entered, and says how many observed calls the source reading missed —
those being the calls through variables, which is the whole reason for running
it.

## 1.66.0

**Run it and watch.** The diagrams drew only calls that reading could be sure
of, which left out `self.provider.run()` — and in a well-made system that is
most of the interesting calls. MARE's `agents.py` drew no edges at all for
exactly that reason.

Now a file's diagram offers to run the project and record what actually called
what. On a class whose collaborator is injected, the trace produces
`Engine.run → Provider.call`: the edge that cannot be read off the source at
all.

**About running it, plainly.** It happens in a subprocess, never in the
application process, never automatically, and it is killed after a timeout that
is reported rather than disguised as an empty result. That stops an accident,
not an attacker — the code can still read files and open sockets as whoever runs
the server. The panel says so before you press anything, because a subprocess
with a timeout is not a sandbox and calling it one would be worse than saying
nothing.

Results are labelled *observed, not inferred*, and anything the static diagram
does not draw is precisely a call through a variable.

Found while building it: **`<frozen runpy>` is not a path**, but `abspath()`
resolves it against the working directory — which is the project — so every
runpy and posixpath frame looked like project code and the first traces were
mostly the machinery that started the program.

**Also asked for, also done:** the diagram surface is the same squared paper as
the design canvas, and every box can be dragged. A drag is not treated as a
click, so rearranging a module does not open it.

## 1.65.1

**Fixed: the codebase reader broke on any path through a symlink.**

On macOS `/var/folders` is a symlink to `/private/var/folders`. The reader
resolved the *file* but not the *root*, so the two looked like different trees
and every `relative_to()` raised:

```text
'/private/var/.../proj/m.py' is not in the subpath of '/var/.../proj'
```

Both are resolved now, or neither, in all five places that walk the tree. Linux
does not reproduce this by accident, so the test now reaches the project through
a symlink deliberately — and the path-escape refusal is checked in the same
place, because resolving more paths is exactly the change that could have
weakened it.

This is why the suite runs on your machine as well as mine: it is a real
platform difference, and it would have hit any project reached through a linked
directory, not only a temporary one.

## 1.65.0

**A codebase becomes diagrams.** Two of them.

**Every module, as one picture.** Each module a box, each import a line,
ordered so the most depended-upon come first and the entry points last. The
ones more than five modules import are outlined in purple. Click any box to go
inside it. On MARE v0.3: 34 modules, 247 imports, no cycles, with `mare.models`
sitting at the bottom where 114 references land.

**Each file, as its own diagram.** Classes with their methods indented beneath
them, module-level functions below, and a line for every call one makes to
another.

**Only the calls it is sure about.** `self.step()` is certain and is drawn.
`self.provider.run()` is not — which object that provider is cannot be known
without running the program, and drawing it would mean guessing. Those are
counted and reported instead: MARE's `agents.py` draws no edges at all and says
so, because all 29 of its calls go through injected providers. That is a true
fact about the design, and a diagram that invented arrows would have hidden it.

**It is deliberately not the design canvas.** That graph carries shapes and
parameter counts and generates PyTorch from them; a Python module has neither,
and putting one there would make every check downstream meaningless. A test
asserts the module diagrams never touch `state.graph` or open the canvas.

Fixed while building: `from mare.models import A, B, C` was listing three
symbols as three modules reached, making every file look far more entangled
than it is.

## 1.64.0

**Read a codebase.** Open a zip or tar of source and see what is in it: the
folder tree on the left, and for any file its classes, its methods and its
source. Nothing is executed — the archive is unpacked, parsed with `ast`, and
described.

This is deliberately not the model importer. That looks for `nn.Module`
subclasses it can trace onto the canvas, and pointed at a research engine it
finds nothing and says nothing useful. Most code is not a neural network.

What it says about any Python project:

- **The tree**, with `__pycache__`, `.venv` and the rest left out.
- **Per module** — classes with their bases, methods and first docstring line;
  module-level functions; line counts.
- **The import graph**: which modules depend on which, which is most depended
  upon, and whether there are cycles. A cycle between modules is the same
  defect as a cycle in a proof DAG — there is no order in which the pieces can
  be understood one at a time.
- **What it depends on outside itself**, ranked.
- **Files that will not parse**, reported rather than skipped: dropping them
  quietly would make every total a little wrong.

Two things found while building it, on a real 34-file project:

- **`from pkg import b` was recorded as an import of `pkg`**, discarding which
  module `b` is. Every such edge pointed at the package instead of the module,
  which hid import cycles completely — a deliberately cyclic fixture came back
  clean. Fixed, and the real project's edge count went from 81 to 247.
- **An archive naming `../../owned.txt` would have been extracted.** Python's
  own guards here differ by version, so the check is done in the reader where
  it can be relied on, and the same check refuses a request to read a file
  outside the project.

## 1.63.0

**The papers scout keeps going, and proves the papers it keeps.**

A round that returns nothing usable is a failed attempt, not an answer, and
leaving it on screen serves no purpose. So the scout now asks up to five times,
each a different hypothesis about why the last one failed:

    as asked
    asking for a model of it
    asking for the dynamics rather than the task
    asking for a compartmental description
    asking straight for a well-posedness result

**And the test for "modellable" is now reading the paper.** Matching a question
and naming mathematics are cheap tests a title can pass. The scout fetches each
promising candidate, ingests it, and keeps it only if a passage claims something
is unique, stable or conserved — quoting the passage that convinced it. A paper
reporting 91.2% accuracy is read and rejected; one stating a theorem about a
two-compartment system is kept. It stops as soon as it has enough.

- **Papers read and rejected are reported**, so the rounds are legible rather
  than a silence.
- **An unreachable search stops the loop immediately** instead of asking the
  same question five more ways. Nothing is wrong with the question when the
  phone is off the hook, and it says which host refused.
- Fixed while testing: the wrapper that finishes a scout wiped the explanation
  the scout had written, because it assigned the empty string over it.

When every round comes back empty it says so about the subject rather than the
search: a task like classifying images has no uniqueness theorem to find, and
the code scout and Draft a design are the tools for those.

## 1.62.0

**Two real gaps in the papers scout, both mine.**

**It was ranking papers by the wrong thing.** On "differential diagnosis from
chest Xrays" the top result was *Effect of transcriptional delay on ribosome
abundance control* — not a near miss but a different subject. The library works
out how well a paper matches the question and how much mathematics it names, and
my first ranking threw both away, scoring on fetchability and citation
recurrence alone. Under that rule the ribosome paper scored 8 against an
on-topic paper's 1; it now scores 12 against 20. Being readable here is a
convenience and cannot outweigh being about something else.

Each card now says whether the paper matches the question at all, and a search
where none of them do says so rather than ranking the wrong papers quietly.

**Following the reference lists collapsed under 503s.** Six reviews means six
requests in a row, which is a burst, and Europe PMC answers a burst with
*Service Unavailable*. Every one failed and the stage reported "0 distinct
references" — and that is the stage that finds the paper actually worth
modelling, so losing it lost the best half of the search. Requests are paced to
about three a second and temporary refusals are retried with backoff. A 404 is
not retried, because it means never rather than later.

The fetching itself was working, incidentally: that run did return 12 papers with
5 fetchable. What failed was the part that would have found better ones.

## 1.61.0

**The missing step was real, and it was my rule that was wrong.**

The code scout refused to supply any constructor argument, on the grounds that
guessing makes the evidence meaningless. That is true of an *unverified* guess
and wrong about a verified one. `depthwise_separable_conv(nin, nout)` is plainly
two channel counts; if the class builds at exactly PyTorch's parameter count and
a batch goes through it, the hypothesis has passed. My rule left whole
repositories unreachable for want of the number 3.

The scan now records the *names* of the required arguments, not just how many.
A numeric one is inferred from its name and the input shape, then built, counted
and run — and reported, so it can be corrected. On the same search that returned
nothing before:

- `depthwise_separable_conv` — 4 layers, **123 parameters, matching torch
  exactly**, built with `nin=3, nout=32`
- `SeparableConv2d` — 99 parameters, matching exactly
- `Xception` — 170 layers, **22,855,952 parameters, matching exactly**

**A structural argument is still refused**, and the distinction is the point.
`Block` wants `in_filters, out_filters, reps`, and `reps` is a design decision
rather than a number derivable from a shape. Inventing it would make every
figure reported about the result meaningless. It says so, and names which
argument defeated it.

**And a paper now leads somewhere.** The papers scout found papers and stopped.
Findings with fetchable text open in *Paper → spec*, and the results say plainly
that a paper does not go on the canvas directly — it becomes a residual, the
residual is checked, and the result becomes a placeable layer. That is the route
the Bergman glucose model took, and it is now one press from a search result.

## 1.60.1

**Why nothing reached the canvas: none of those results had imported.**

The mechanism works — checked end to end on a real search, not a mock.
`MobileNetV2` from chenyaofo/pytorch-cifar-models imports exactly, carries a
155-node, 164-edge graph through JSON, and lands on the canvas with its
provenance badge.

But every result in the searches so far was a refusal, a class wanting a
config, or an inexact import like `Xception`. A class becomes a button only
once it has been built at the right size, so no button appeared — and the page
never said why, which makes an absent button look like a broken one.

- **The results now say how many can reach the canvas**, and when the answer is
  none, that it is a real answer about this search rather than a missing
  feature.
- **Each repository card says the same** when none of its classes can be
  opened.

No new button was added, and adding one would have been the wrong fix: placing
an unverified graph is exactly what the checks exist to prevent. `Xception`
traced 576 parameters short of the real model, and a canvas holding that would
give wrong numbers for size, precision and ablation while looking perfectly
healthy.

To see it work, search something whose repositories hold plain modules —
"pytorch cifar classification models" returns `MobileNetV2` — rather than
language model code, where nearly everything takes a config.

## 1.60.0

Three things from using the scouts in anger, all fair.

**Errands are kept.** Forty seconds of searching the internet should not be lost
by clicking away, and two searches for the same thing return slightly different
repositories — worth comparing rather than only regretting. Finished scouts are
written to `scouts/`, listed under *already sent out*, and reopened with their
findings intact. This also fixes the vanishing results from 1.59.1 at the other
end: uvicorn reloading emptied the register, and now the errand outlives it.

Found while testing: **the status was set before the file was written**, so a
client that saw "done" and immediately asked for the history could find nothing
there. The errand is now on disk before it is called finished.

**"Explain this design" says which design.** It reads whatever is on the canvas,
which was left to be inferred. The card now names it — *"It will read GPT2 — 18
layers on the canvas now"* — and says plainly when the canvas is empty rather
than offering to explain nothing.

**A design placed by a scout says so, on the canvas.** A badge above the
flowchart reads *"drafted by a scout · Small CNN"* with a link straight back to
the results it came from. That answers the real question — whether the thing you
are looking at is the candidate you chose — and going back no longer costs the
results, since they are kept now. The badge disappears when the canvas holds
something else, so it can never claim a design it did not put there.

## 1.59.1

**The blank panel was a bug. The "refused" lines were not.**

- **Fixed: a scout the server had forgotten painted an empty panel** headed
  *"undefined · undefineds"*. The poll was rendering a 404 body as if it were a
  snapshot. The usual cause is uvicorn reloading on a saved file, which empties
  the register while the scout is out — it now says exactly that, and to send it
  again.
- **It was trying test files.** `tests/test_parametrize.py` and
  `test_linear4bit.py` hold stubs for exercising something else, and importing
  them teaches nothing about the repository. Tests, examples and benchmarks are
  set aside now, so the classes it tries come from `lit_llama/model.py` and
  `bitsandbytes/nn/modules.py` instead. They are still counted, so the totals
  stay honest.
- **Four identical refusals are now one conclusion.** The three kinds have
  different answers and only one is a dead end: classes wanting a config
  (Import can supply one — a scout cannot, because guessing the values would
  make every number it reported meaningless), classes needing packages this
  machine lacks (install them), and classes that cannot be traced at all
  (a real dead end for importing, though the source is still readable).

The refusals themselves are the feature working. `GGMLLayer` needs the `gguf`
package; NVIDIA's `Discriminator` branches on tensor values; lit-llama's four
classes all take a config. Each of those is true, checked by running it, and
more useful than a confident guess would have been.

## 1.59.0

**A fourth scout: "Draft a design for me."** Yes — it puts a network on the
canvas.

Describe what you want, optionally give it an input shape and a number of
classes, and it finds the guided builds closest to the description, assembles
each one whole, refits it to your shape and head, and **checks it before
offering it**: shapes resolve, the parameter count matches PyTorch, and a batch
goes through. Only then is it placeable, in one press.

A real run on "classify small colour images" with `3,32,32` and 10 classes
returned four candidates, all four assembled and ran — 60,554 parameters each
for the convolutional ones, with the input shape and head refitted and both
changes listed on the card.

It assembles from patterns that exist rather than inventing an architecture, and
that is the reason the result can be checked at all. A drafted design that fails
any of the three checks is shown with what went wrong and cannot be placed;
`placeDraft` re-checks the finding rather than trusting that the button was
hidden.

Also added: `assemble()`, which turns a guided build's plan into one graph. The
frontend had always walked those a step at a time and nothing did it in one go,
which is what a scout needs.

## 1.58.0

**Scouts.** Three errands that go and look, and then check what they found.

The useful thing about a scout here is not that it can search — anyone can
search — but that this application can *verify*. So every finding ends with
evidence produced by running it, and the shortlist is ranked on that rather than
on stars or citations.

- **Find code worth importing.** Searches GitHub, downloads each repository,
  scans it, and tries to import the classes it finds. Reports which imported and
  at what size, and the specific reason the rest refused. A real run on
  "residual network cifar" found `GoogleNet` importing as 225 layers with
  6,402,564 parameters matching torch exactly — and `BasicBlock` refusing
  because it takes two constructor arguments, which were not guessed at, since
  a guess would make the evidence worthless.
- **Find a structural result.** Searches Europe PMC and arXiv, follows the
  reference lists of the reviews, and ranks by whether the text can actually be
  fetched — a paper that cannot be read here cannot become a layer here,
  however good it is.
- **Explain this design.** Walks the canvas layer by layer: the equation with
  this network's own numbers, where the parameters are, what each setting does.
  Needs no internet.

**An inexact import is not a success.** One class traced to 6,040,456 parameters
where torch says 6,789,408. The graph is not the model, so every number taken
from it afterwards — size, precision, ablation — would be about a different
network. Those are marked, scored below the ones that refused outright, and
cannot be opened on the canvas.

An exact one can, in one press, because it was already built once to earn its
place on the list.

Also fixed: the Python 3.11 parse check was walking the repositories the scouts
download, and failing on somebody else's Python 2. It now covers our own code
only.

## 1.57.0

**A run now says how much data there is per parameter, and how much of it will
be seen.**

Two numbers that explain most disappointing runs, and neither was on screen
anywhere. A GPT-2 trained on a 470,937-character corpus is **346 parameters per
character**, seeing the corpus **1.09 times** in five epochs of 1,600 crops.
Both are arithmetic, so they are stated rather than guessed at:

> *163,037,184 parameters against 470,937 training values — 346 per value. A
> network with that many parameters per value can memorise the set rather than
> learn from it. Falling validation loss is the thing to watch; if it turns
> while training loss keeps dropping, that is what happened. This run will see
> the data about 1.1 times over. Little of what a model can learn is learned in
> one pass.*

Neither figure refuses anything. Plenty of useful work happens at ratios like
these deliberately, and a tool that blocked it would be wrong more often than
the ratio is. But it should not be invisible, and it was.

Fixed while writing it: the first version called the report before the data
loaders existed, which is an `UnboundLocalError` rather than a report. The test
now pins where it is called as well as what it says.

## 1.56.1

**Fixed: sampling failed on any prompt shorter than the context length.**

`RuntimeError: shape '[1, 64, 12, 64]' is invalid for input of size 15360` —
which is a twenty-character prompt meeting a sixty-four position model. 15360 is
20 × 768.

A model written with explicit reshapes has its context length baked into its
arithmetic: the imported GPT-2 block reshapes to `[B, 64, 12, 64]`, so it cannot
take a shorter sequence at all. The sampler was passing the prompt at whatever
length it happened to be. It now pads the window to the full context and reads
the prediction from the last real position.

Short prompts, an empty prompt and an over-long one are all tested.

This one only surfaced because 1.56.0 made sampling actually run for a design
labelled `classification`. Three versions of fixes each uncovered the next
thing, which is what it looks like when a path has never been exercised end to
end rather than when something has regressed.

## 1.56.0

**One determination, used everywhere.** Last version I made the loss follow the
tensors instead of the Output layer's label, and left four other places still
asking the label: the training accuracy, the validation accuracy, the perplexity
and the sampled continuation. So a design labelled `classification` trained
correctly and then reported no perplexity and produced no sample — which is why
a run that worked still looked like it had not.

The question is now asked once, at the first batch, and the answer read
everywhere. Verified on a deliberately mislabelled model: samples after each
epoch, perplexity 11.55 → 9.69, accuracy climbing.

**Precision can be measured on trained weights.**

Drift on untrained weights describes the shapes rather than the model, and the
difference is real: on the same design, 4-bit drift was 0.131 untrained against
0.112 trained. The Precision view now takes a checkpoint, says which weights a
number came from, and says plainly when the answer is about the shapes instead.
Weights from a different network are refused rather than half-loaded.

**A correction to something I said.** I suggested the validation loss sitting
below the training loss might mean the text split was leaking. It is not: the
loader splits the corpus at 90% and takes disjoint halves. The gap is that the
training figure is an average over the epoch while validation is measured after
it — on a repetitive corpus that alone accounts for it. I should have read the
loader before offering the theory.

## 1.55.0

**Fixed: a model that predicts at every position could not train.**

`RuntimeError: Expected target size [64, 50257], got [64, 64]` — which describes
the tensors and not the mistake. The mistake was mine, in two places, and the
same one both times: the training loop decided how to compute the loss from the
Output layer's **label** rather than from the shapes in front of it.

A design that emits a distribution at every position of a sequence is a language
model whatever its Output layer says. Both the loss and the accuracy now follow
the tensors — and the accuracy check was the second place, producing a different
error from the same cause, which is why fixing the loss alone only moved the
failure.

- **The shipped GPT2 example was mislabelled.** Its Output said
  `classification`; it is `language_modeling`, and now says so.
- **A design still labelled wrongly now trains anyway**, and says once that it
  is being treated as a language model and which setting would make that
  explicit.
- The note fires once. My first version guarded it with `not job.notes`, and
  `emit("note")` appends nothing to that list — so it would have printed on
  every batch.

Verified on a per-position model labelled `classification`: loss 3.17 → 2.32
over three epochs with accuracy climbing, where before it did not start.

## 1.54.1

**Fixed: "blocked" was as silent as "error" had been.**

Last version I made a failed run explain itself and fixed exactly one of the two
branches that can fail. The other — a run the server refuses before it starts —
still wrote its reason to the collapsed log and put one word in the corner. So
"error" became "blocked" and told you no more than before. That is a poor way to
fix something, and the fix now covers every way a run can end badly:

- **Refused before starting**: the reason and every listed problem appear in the
  panel.
- **Failed while running**: unchanged from 1.54.0.
- **The connection dropped**: previously ended the run in silence, which looks
  exactly like a run that finished. It now says the stream was lost and that the
  job may still be going on the server, and shows *disconnected* rather than a
  status that implies it stopped.

A test now walks every place the training status is set and requires the failure
states to explain themselves. Verified by silencing one branch and watching it
fail — which is what I should have done when I wrote the first half of this.

## 1.54.0

**A failed run now says why, above the button that started it.**

The reason was being written into the log strip along the bottom of the panel,
which is usually collapsed. So what a failed run actually said, on screen, was
the word *error* in a corner — which is how a question like "what is the error
still" comes to be unanswerable from a screenshot. The message appears in the
panel now, and a new run clears the last one.

**The corpus hint changes the design instead of describing the change.**

It read "set Embedding vocab and final Linear units to 48" and left you to find
the two layers. It is a button now. On GPT2 that mismatch is 77M parameters of
embedding table serving a 48-symbol alphabet — worth acting on, and worth acting
on in one press. The change is undoable, and it writes back to the workbook
rather than only the canvas, which a sheet-level edit would otherwise lose.

Worth stating plainly: **the vocabulary mismatch is not itself an error.** A
vocabulary larger than the corpus simply leaves those rows untrained, and the
loss starts near log(50257) instead of log(48). It is waste rather than
breakage, and the panel now treats it as such.

## 1.53.0

**Fixed: training GPT2 did nothing, for two reasons at once.**

**A workbook was being trained one sheet at a time.** GPT2's model sheet places
twelve `Subgraph` nodes standing for a class the `block` sheet defines. Only the
open sheet was sent, so the generated file named a class it did not contain and
the run died with *"NameError: name 'Block' is not defined"* — true, and no help
at all. The page now sends the whole workbook when there is one, and the whole
workbook is generated.

**And GPT2 was pointed at MNIST.** A language model reads token indices; MNIST
hands out images. There is no sensible reading of a picture as a sentence, and
the failure was not polite about it: the image loader, asked to resize a picture
into a token sequence, aborted the process. The pairing is now refused before
anything is built, in the endpoint where the message reaches the form:

> *This design reads token indices — its Input is a sequence of 64 whole
> numbers, which an Embedding turns into vectors. MNIST digits hands out images.
> There is no sensible way to read a picture as a sentence…*

The reverse is refused too, and the pairings that do work are untouched.

**Caught by my own test while fixing it:** the new message used a backslash
inside an f-string expression, which Python 3.11 rejects. The same fault as
`mathbook` in 1.22.1, found the same way.

## 1.52.0

Three faults from one session with minGPT, all of them fair.

**The Code tab threw you out when you clicked a layer.** Selecting a layer
switched the panel to Layer unless the open tab was on a list of exceptions —
a list that had grown with every new tab and never gained Code. So clicking a
layer to find its line closed the file you were reading it in. Only two tabs are
useless without a selection, so those are named instead: a list that stays short
rather than one that goes stale.

**The argument box looked like it wanted a count.** It said "1 argument needed",
the box was too narrow to show it, and what survived was "1" — which reads as a
value. It now shows the name from the class's own signature, `config` for
minGPT's three, and a line above the list says plainly that the box is *what to
pass*, not how many: build it in Setup and name it here.

**Training a design with no weights failed with torch's message, not ours.**
Importing `NewGELU` gives exactly that: an elementwise power, an add, a tanh and
a multiply, with nothing learnable anywhere. The optimizer then says "optimizer
got an empty parameter list", which reports what broke and not why. It now says
there is nothing to train, and which kinds of layer would give it something —
before the run starts rather than inside it.

## 1.51.1

**Fixed: after importing, the design was nowhere to be seen.**

Two faults, both of which only appeared once the launch pad became the page that
opens — a regression I introduced in 1.42 and did not go back and check.

- **Importing left you on the launch pad.** The design loaded correctly and
  nothing said so. Anything that loads a whole design — an import, opening a
  saved one, opening a past run, building from a domain — now brings the canvas
  up, which is the point of doing it.
- **The fit was computed against a hidden canvas.** A hidden page has no size,
  so the graph was centred inside a zero box and placed off screen. Pressing
  Canvas afterwards showed an empty-looking canvas with the design outside it.
  A fit asked for while the canvas is hidden is now remembered and performed
  when it appears.

A test holds both: that `fitView` refuses to compute from a zero-sized canvas,
that the deferred request is honoured, and that every route loading a design
reaches the canvas.

## 1.51.0

**The assistant advises now, and it advises about your design.**

Opening the dock reads the graph and answers two questions: what the selected
layer is doing, and what this particular network invites next. A list of general
advice is the same list for every network, which is the same as no advice — so
nothing is suggested that the graph does not actually ask for.

**The selected layer**: its shapes in and out, its parameter count and share of
the whole, what it is for, and what each of its settings does in the terms that
matter — *"5×5 is 2.8× a 3×3; two stacked 3×3 see as far as one 5×5 for fewer
weights"*, *"more heads is free — the width is split, not multiplied"*.

**What the design invites**, worst first, each with what it would cost:

- Two dense layers with nothing between them, which compose to one dense layer.
- A convolution with no normalization after it.
- A `Flatten` handing 65,536 numbers to a dense layer — with the arithmetic:
  *"that one layer is 33,554,432 weights on its own; pooling first would save
  about 25 million."*
- Attention over embeddings with no positions, so word order is invisible.
- Four convolutions deep with nothing carrying the gradient back.
- The layer holding most of the parameters, named.

Each suggestion has a **Do it** button that runs the edit. A clean design is told
so plainly: *"nothing structural stands out — that is not praise, it means the
next question is empirical, which is what Studies is for."*

Nothing here predicts that a change will help. Whether it helps is what a study
measures; this says what is worth measuring.

## 1.50.1

**Fixed: the 8-bit row did not run on Apple silicon.**

It used torch's dynamic quantization, which needs a quantized backend — and
which backends exist differs by machine. On x86 there are four; on Apple silicon
there is qnnpack, and the path this took was not available. So the row reported
"unavailable" for a scheme that is perfectly measurable, and the test asserted
its presence and failed.

Both integer schemes now go on the grid the same way, with no backend involved.
That removes the platform dependency, and it also makes the two rows comparable
— which matters more than using the vendor kernel for one of them. The test now
asserts every scheme runs rather than assuming it: a measurement that depends on
the machine's kernels is not the same measurement everywhere.

## 1.50.0

**A Precision view, in the Run tab.** Reads the design's weights at lower
precision and measures how far the output moves. Nothing is retrained.

This is the transformation behind a release like NVIDIA-Nemotron-…-NVFP4: same
architecture, same training, same weights read at fewer bits. What it saves is
arithmetic and knowable in advance; what it costs can only be run.

- **float16, bfloat16, 8-bit integers, and 4-bit in groups of 64** — the last
  being the shape of an NVFP4 or AWQ release. Size is computed including the
  scale each group carries; drift is measured by pushing the same batch through
  both models.
- **Which layer objects.** Every layer is quantized on its own, with the rest
  left alone, and the results are ordered worst first. On a small convolutional
  network the **head, at 1,280 parameters, moves the output more than the
  802,816-parameter hidden layer**. That is the "keep the last layer in higher
  precision" rule of thumb, arrived at by measurement rather than by repetition —
  and which layer it is depends on the network, which is why it is worth
  measuring.

A mixed-precision release is that list acted on: the layers that tolerate four
bits go to four bits, and the one or two that do not are left alone.

The 4-bit numbers come from putting the weights on the grid a 4-bit format would
use and reading them back as floats. The arithmetic error is therefore exactly
right and the size is calculated rather than observed — reporting a measured
error and a computed size is honest; reporting a measured size for a format
torch cannot store would not be.

## 1.49.0

**Fixed: "Check and save" saved, and said nothing.** The checks passed, the file
was written, the domain registered — and the page showed only the check results,
which reads as a save that did not happen.

Two faults, both mine:

- The failure path was a bare `return`. A save that was refused, or that got no
  answer, produced no message at all.
- The success path refreshed the layer palette *before* writing the
  confirmation, so an exception in that refresh swallowed the only sign that
  anything had been saved. The refresh is now guarded and the confirmation does
  not depend on it.

All four outcomes — saved, refused, no answer, refresh failed — now say so.

**And the step that was missing: "Put it on the canvas."**

Saving a spec registers a domain, which is a file. A saved domain now offers to
build the smallest network that runs it — an input, the layer on its covered
arm, an output — and opens it on the canvas with the Maths tab showing the
theorem it came from. That is the moment a paper becomes a model, and until now
nothing told you it had arrived or how to reach it.

Also: two saved specs can share a title, so the starter list shows each one's
key beside it.

## 1.48.1

**Fixed: the tick bar was still clipped, and stacking it did not help.**

The cause was a name collision. `.pickbar` was already the 13px progress bar in
the walkthrough's prediction list, with `overflow:hidden` — so the panel was
being clipped to one cut-off line by a rule written for something else
entirely. Everything about my own rule was correct, which is why changing it
twice changed nothing.

The panel is `.choosebar` now.

**A test for the whole class of bug.** CSS does not replace a repeated rule, it
merges with it, which is worse than replacing. The check flags a class that is
both a fixed clipped box and a container, since whichever is meant will come out
clipped. Two rules that simply add to each other are left alone — that is normal
and there were two such pairs already, correctly ignored. Verified by putting
the collision back: it reports `.pickbar`.

This is the second time a name reused for two things has cost a version. The
first was two functions called `scanFolder`, where the later definition silently
replaced the earlier.

## 1.48.0

**Start from a spec that works.** The check was right to reject a template with
its placeholder residual still in it — but being told the residual is missing
does not help you write one, and nothing in the app was helping.

- **Two working specs are offered beside the editor**, with their residuals
  shown: the Bergman one for a compartmental system of differential equations,
  the convex-ridge one for a potential whose gradient vanishes at the answer.
  Load whichever matches your paper's shape and edit it.
- **A rejection now appears beside the editor**, where it gets fixed, rather
  than only in the stage that reports it — and it is split into the separate
  things it names instead of one paragraph. Three problems read as three edits.
- The editor scrolls into view when a check fails.

**Two layout faults fixed:**

- The tick bar above the passages was a rigid row, so the sentence squeezed the
  button until both clipped. It stacks now.
- The three stages were equal columns, so the reading column ran to several
  screens while the other two sat empty at the top. The reader scrolls within
  itself and the other two stay in view beside it.

## 1.47.0

**The bridge from reading a paper to having a spec.** Until now the passages
appeared and then you were on your own with an empty editor, which is a gap I
should have closed when I built the search.

- **Tick the passages that carry the result**, then *Draft a spec from these*.
  The choice matters more than it looks: the top-ranked passage is not always
  the load-bearing one, and a draft made from the wrong theorem models the wrong
  thing confidently. So the choice is the reader's and it is carried through —
  `propose` takes the chosen indices rather than the whole paper.
- **With a proposer** (`ANTHROPIC_API_KEY` set) it drafts a candidate spec from
  those passages alone.
- **Without one** it fills the skeleton with what is actually known — the title,
  the source, your chosen passages, and any displayed expressions found — and
  leaves the residual blank. That is the part nothing here can honestly guess,
  and a plausible guess to correct is worse than a blank to fill.
- The passages you chose are shown beside the editor while you write, so the
  theorem is in front of you rather than scrolled away.

## 1.46.1

**Fixed: pressing "Read this one" looked like it did nothing.**

It was working — the passages were being fetched and ranked correctly. The
trouble was where the answer appeared: in the reading stage, which sits below a
results list that can run to thirty papers. Press a button, get no visible
reaction, and it does not matter that something happened somewhere.

- The button now says **reading…** while it works and goes back afterwards.
- A note appears beside it: how many passages were found, or the reason it
  failed. A paper outside the open access subset returns a 404 from the full
  text service, and that sentence now lands next to the button rather than only
  where the passages would have been.
- The reading stage scrolls into view when the text arrives.
- All three outcomes — read, refused, no answer — leave the button usable again.
  The first version could strand it saying "reading…" after a failure.

## 1.46.0

**Search for the paper, from inside the app.** Paper → spec now opens with a
question box: ask for the property or the system you want, and it searches
Europe PMC and arXiv, follows the reference lists of what it finds, and returns
a reading list you choose from.

Results come in four groups, because they are found four different ways:

- **Directly on the question** — matched the query itself.
- **What the reviews point back at** — turned up repeatedly in the reference
  lists of the well-cited reviews. This is usually where a modellable result
  actually is; the paper that states the theorem is rarely the top hit.
- **Reviews and surveys** — good for orientation, rarely the result.
- **Preprints** — from arXiv, where the source is available so the equations
  come through exactly rather than through a PDF.

Each result shows who, when, how often cited, how many reference lists it
recurred in, and why it was kept. **Read this one** pulls the full text and
ranks its passages straight into the reading stage.

- **A paper whose full text cannot be fetched offers no button.** Only the open
  access subset has retrievable text; a PMCID is not enough. A button that can
  only fail is worse than no button.
- **A network failure is not reported as an empty result.** The search library
  swallows an unreachable host and returns nothing, which reads as "no papers
  matched" when the truth is "nothing was asked". Those are different answers
  and the page now says which one it got, quoting the error.

This is the only part of the app that reaches the internet, and it says so.

## 1.45.0

**The six architectures that were missing are here.** All twenty-five on the
chart can now be built from layers in the palette.

- **GraphAttention** — attention over a node's neighbours, learned per pair
  rather than fixed by the degree. Non-edges are masked before the softmax, so
  it attends only where the adjacency allows; attention over a fully connected
  graph would just be attention.
- **MessagePassing** — the general form the others are instances of: build a
  message from each connected pair, aggregate, update.
- **CapsuleLayer** — dynamic routing by agreement, three rounds by default.
- **SpikingDense** — leaky integrate-and-fire neurons over simulated time, with
  a surrogate gradient, because a spike is not differentiable.
- **RBM** — with `gibbs()` and `free_energy()`, so a recipe can do contrastive
  divergence. Stacked these are a Deep Belief Network's body; the layer-wise
  pretraining that makes it one is a training procedure and the block says so.
- **Sampling** — the reparameterisation trick for a VAE. Random while training,
  the mean when evaluating, and it owes the loss a KL term, which `kl()` gives.

Each is tested for the behaviour that makes it that architecture, not only for
producing a tensor of the right shape.

**Two real defects found by testing behaviour rather than shape:**

- **Capsule routing was inert.** At the initialisation I first wrote, the
  predictions were so small that squash returned nearly zero and three rounds of
  routing differed from one by 5.6e-6. Shapes were right, parameter count was
  right, and the defining feature of the layer did nothing. Scaled by fan-in it
  now moves the output by 0.41 and the capsule norms sit near 1 as squash
  intends.
- **A design named after a layer shadowed it.** Calling a design `ResidualBlock`
  put a class of that name in the same file as the prelude defining the layer,
  and the model silently shadowed it — surfacing as a TypeError about arguments
  the model does not take. Reserved names now get `Net` appended, and the
  emitter and the loader take the name from one function instead of two, which
  is how they came to disagree.

## 1.44.0

- **The launch pad is what opens.** The canvas is one click away and always was,
  but arriving at an empty canvas tells you nothing about what this can do.
- **The assistant dock is about two and a half times the size** — 620 wide, up
  to 760 tall, with room to read a review rather than scroll one.
- **An Implicit domains page**, which is the detail that was missing.

Each domain is listed with its theorem and its source, and every arm gets a card
showing what it actually is: state width, trainable parameters, whether the
first parameter's transform is free or constrained, whether the state is
confined to the positive orthant, the residual expression itself, and either
*Guaranteed* with the claim or *No guarantee* with the condition that was
broken.

Three things worth saying about how it is built:

- **The facts come from the built layer describing itself**, not from the spec
  that asked for it. The page cannot claim a width or a parameter count the
  layer does not have.
- **The controls are shown as prominently as the covered arm.** They are the
  same size, the same shape and one condition apart; seeing them side by side is
  the whole point, because the guarantee is then the only difference.
- **Place this on the canvas** puts the arm down as a layer, so reading about a
  structure and using it are the same gesture.

*Check them all* runs the bench's validation across every registered domain and
reports each one's counts as it goes.

A test asserts every domain has exactly one covered arm, that all its arms cost
the same, and that each control says which condition it breaks — the page would
otherwise be able to show an unfair comparison and look fine doing it.

## 1.43.0

**The launch pad is a full page now**, and the assistant follows you around.

- **Say what you want and see what matches.** The box searches the 101 guided
  builds and ranks them as you type. It searches rather than generates, because
  searching is what can actually be delivered — a box that promises to build
  whatever you describe and then does not is worse than one that says what it
  does. When nothing matches it says so and offers the empty canvas.
- **Three worked things to try**, one starter, one working, one involved, taken
  from the guided builds rather than written out again.
- **Six routes**, each saying what it is for.
- **What is already in the workspace**, one click from opening.

**An assistant dock.** The assistant already lived in a tab beside the canvas,
which is the right place while designing and no place at all on the launch pad
or the projects list. It now also floats, reachable from anywhere, with the same
commands and a button to move it back beside the canvas.

It opens by saying what it is for: it reads the design and can change it, and it
does not invent networks from a description. Saying so up front is better than
letting somebody find out by asking.

**A bug the test caught before you did.** The dock posted `text` where the
endpoint reads `message`. A reply comes back either way — the wrong one, the
"ask me to change something" fallback — so it would have looked like a working
assistant that never understood anything. The check now asserts the field the
dock sends is the field the endpoint declares.

## 1.42.0

**A launch pad**, first in the sidebar: six routes in, each saying plainly what
it is for — design a network, learn how one works, bring a model in, see what it
actually does, train and compare, turn a paper into a layer. Below them, the
designs already in the workspace.

A door rather than a dashboard. Somebody arriving does not want a summary of
their account; they want to know what this can do and to be one click from doing
it.

- **A test asserts every route goes somewhere real** — that the page exists, that
  every function a route calls is defined, and that no route fakes a click on a
  control it does not own. The import route did exactly that, so opening the
  import dialog is now a function the app exposes rather than something that
  happens to a button.

**The bench is upgraded to 0.9.5.**

- **The Bergman glucose–insulin minimal model is now a placeable layer** — a
  1979 physiology paper, through the spec pipeline, into the palette. That is
  the loop working end to end on something that was never about neural networks.
- Twelve arms across five domains now, with `positive_rates`, `no_decay` and
  `signed_decay` joining.
- `paper_to_spec.py` comes with it: research question to candidate papers to
  spec skeleton, searching Europe PMC and arXiv. The library is here; it is not
  yet wired to the Paper page, which is the obvious next piece.

## 1.41.0

**The Paper → spec page has a real design**, and the reason it looked like that
was a one-word omission.

- **Fixed: the page painted no background**, so the dark page surface showed
  through and its heading was dark text on dark. Every other page sets one and
  this one was simply never added to the list.
- **A test now asserts every page paints its own background.** It immediately
  found a second one — the Studies page had the same gap, less visibly. This is
  the third time the dark surface has shown through something; it should be the
  last.

The page itself is now three numbered stages rather than two loose columns:

1. **Read it** — a drop zone that takes a PDF by drag or click and names the
   file once it has one, or a box for pasting the theorem.
2. **Write the spec** — Propose beside the editor, with its answer, refusal
   included, shown next to it rather than below the fold.
3. **Check it, then keep it** — Check, or Check and save, with the result in
   place. Before anything runs it says what the checking is for rather than
   sitting empty.

Every control was driven headlessly after the rewrite to confirm the handlers
still attach, since all the element ids changed.

## 1.40.1

**Fixed: the paper test failed on any install that has an account.**

It drove the endpoints over HTTP, and those routes require a signed-in user once
a workspace has one. My container had no accounts, so the test passed there and
failed everywhere real — the same class of mistake as the release archive
carrying my own state.

The test now calls the endpoint functions directly. Signing in would have meant
registering an account in the user's own data to test something that is not
about authentication; the auth behaviour is covered by its own checks. The suite
now passes both with accounts enabled and without, which is what I should have
verified before shipping it.

## 1.40.0

**Paper → spec, in the sidebar.** The last piece of the bench that was not here.

Drop a PDF or paste the theorem, read the ranked passages, write the spec, check
it, save it — and the ImplicitEquilibrium layer offers it as a domain
immediately, with no restart. A paper becomes a layer you can place on the
canvas.

The three stages are kept apart, because only one of them involves judgment:

- **Reading** ranks the passages that plausibly carry a structural result. It
  decides nothing; it means reading fifteen ranked passages instead of forty
  pages. A result that never says "unique" will rank low and still be the right
  one.
- **Proposing** is the judgment step and the one to trust least. Without an
  `ANTHROPIC_API_KEY` in the server's environment there is no proposer, and the
  page says so and gives the blank template — the same artifact by a slower
  route. A proposal that refuses is a correct output.
- **Checking** is what makes a proposal worth having at all. You write only the
  residual and the Jacobian is differentiated from it, so the two cannot
  disagree; the rest is physics, which the checks are for.

**A spec that fails is now withdrawn.** Loading a spec registers it, and the
first version left a broken one in the registry offering itself as a layer even
though its check had failed. Anything registered during a check is removed
unless it passes, and a test asserts the registry is left exactly as it was
found.

With this, everything from the bench except its own server and `runs.db` is
here: the domains as layers, the validation from the Layer tab, the ablation as
a study, and now the paper loop.

## 1.39.0

**The ablation runs from Studies: "Does the guarantee help?"**

The bench compares a domain's arms on its own fixed model, which answers whether
the structure helps in general. Run here it answers a different and often more
useful question: whether it helps in the architecture you actually have. Each
arm is your design with one layer's variant swapped, so the parameter counts
match by construction — every trial is an ordinary run, with its own history and
checkpoints, and can be reopened on the canvas.

- The covered arm is badged **covered** in the results table, and each row says
  which condition it satisfies or breaks.
- **A verdict that does not overclaim.** Beating every control reads as the
  guarantee buying something. Beating none says it cost nothing and bought
  nothing. Beating *some* says so and names the control it lost to: "beating one
  control is not beating the condition — whatever that one preserves may be what
  actually matters."

On a first run of the convex domain the covered arm held at 0.693 while the
`flat` control — the same layer with α set to zero, no longer strongly convex —
diverged to 8e10. That is what losing a uniqueness guarantee looks like from the
outside.

**Training in double precision, which the above needed.**

The study failed three times before it ran, and each failure was worth fixing
rather than working around:

- The model is now built in **float64 whenever any of its parameters are**, since
  a layer whose solver runs to 1e-10 cannot be single precision. Warning about
  it in the Needs panel was not enough — the study could not run at all.
- Two helpers used `torch` at module level, where this file imports it inside
  functions. A plain `NameError`, and a reminder that a convention in a file is
  worth reading before adding to it.
- **The validation batches were still float32** after the training batches were
  fixed, so the first epoch trained and then died at evaluation. A test now
  asserts no batch path is left unconverted, rather than trusting that I found
  them all by eye.

## 1.38.0

**The bench's own checks, from the Layer tab.** Select an ImplicitEquilibrium
and press **Check the mathematics**.

*Test layer* asks whether the canvas's arithmetic matches torch. This asks
something harder: whether the layer's mathematics agrees with itself. It runs
the bench's `validate_domain` — the analytic Jacobian against autograd, the
implicit gradients against finite differences, the equilibrium from several
starting points, conservation, scale robustness, training stability — and shows
every check with its measured number.

On the reaction-network domain that is 21 checks, including the Jacobian
matching autograd to 1.85e-17 and the solution staying in its compatibility
class to 4.81e-16.

This is worth having in the designer rather than only in the bench because a
Jacobian with a sign error still converges. The solver looks fine, the loss goes
down, and the gradients are quietly wrong — which the bench's own notes record
as having happened once already.

**What is and is not here.** The `dnn_bench` library is vendored whole,
including `sweep`, `verdict` and `validate`. Its server, its browser UI and its
`runs.db` are not: the standalone bench remains its own application, and the
ablation sweep is not yet wired to Studies.

## 1.37.0

**Every implicit domain is now a layer**, from the 0.7 bench, vendored as
`dnn_bench/` with its `specs/`.

One layer, **ImplicitEquilibrium**, offers each domain and each of its arms:

| domain | where the guarantee comes from | covered arm | controls |
|---|---|---|---|
| `crn` | the topology of a reaction graph | weakly reversible, δ=0 | edge reversed; deficiency 1 |
| `contraction` | a constraint on the weights (monDEQ) | margin 0.05 | margin 0; W free |
| `convex` | the sign of a coefficient vector | coefficients ≥ 0, α>0 | α=0; coefficients free |
| `convex_ridge` | the same, declared as a spec rather than coded | | |

Three different mechanisms buying the same certificate, which is the point: if
the structured arm only separates in one of them, the separation is about that
mechanism rather than about having a guarantee at all.

- All **twelve** domain-and-arm combinations were built through the designer:
  shapes resolve, the canvas parameter count matches torch exactly, and the
  generated file runs.
- **A test asserts the arms within a domain cost the same.** Matched counts are
  what make a control a control; if they drifted the comparison would be
  confounded and nothing else would notice.
- **The Maths tab names the theorem and says whether your arm satisfies it** —
  "theorem applies: yes", or "no — this is a control", with the paper it came
  from.
- **The Needs panel warns when a control is selected**, naming the layer and the
  arm. Choosing one is legitimate and is how you find out whether the guarantee
  was buying anything; it should just never be an accident.
- Domains declared as JSON in `specs/` register alongside the coded ones and
  differentiate their Jacobian from their residual, so the two cannot disagree.

The earlier `EquilibriumCRN` stays: it exposes the reaction graph's shape —
species, linkage classes, extra edges — which the general layer does not.

## 1.36.0

**The Deficiency-Zero equilibrium layer is now a layer you can place**, under a
new *Implicit* category, from work done separately and vendored unchanged as
`crn_deq.py`.

It does not compute its output; it solves for it. The input seeds a chemical
reaction network and the layer returns where that network settles. What makes it
worth having is where the guarantee comes from: most implicit layers need a
constraint on the weights — a spectral norm, a monotonicity margin, a projection
after every step — to be sure a fixed point exists and is unique. The Feinberg /
Horn–Jackson Deficiency Zero Theorem gives it from the *topology of the graph*
instead, so the rates train as `k = exp(θ)` with θ free over all of ℝ and no
projection anywhere.

- Shapes, parameter counts and generated code work as for any other layer:
  a test builds a design containing one and confirms torch agrees with the
  canvas exactly, and that the file runs.
- **The Maths tab carries the theorem** with this graph's own integers:
  `δ = m − l − s = 6 − 2 − 4 = 0`, and says whether the graph is weakly
  reversible, since the guarantee needs both.
- Setting deficiency to 1 keeps the parameter count and drops the guarantee,
  which is what makes it a comparison rather than a smaller model.
- **The Maths tab animates it** as a trajectory spiralling into its fixed point
  from anywhere — the diagram the theorem describes.
- **The Needs panel warns that this design must train in float64.** The solver
  runs to 1e-10, which single precision cannot reach, so it is a property of the
  layer rather than a preference — and without the warning the first batch fails
  on a dtype mismatch with nothing to explain it.

**A wrong number caught before shipping.** The maths panel first printed
`δ = m − l − s = 6 − 2 − 6 = 0`, which does not add up: I had used the length of
the stoichiometric basis, which is the number of species, where the rank was
wanted. A test now checks the printed arithmetic actually holds across several
graphs — a displayed equation that does not balance is worse than no equation.

## 1.35.0

**An End to end tab**, beside Maths: a narrated walk through what happens to the
data, one layer at a time.

Each step gives what arrives, the mathematics applied, what leaves, and what the
values actually look like afterwards — measured from one real example passing
through, not described in the abstract. A ReLU is not said to remove the
negatives; it is run, and the step reports that 49% of the tensor is now exactly
zero and the minimum is 0.

- **Back, Next and Play** step through it; the canvas highlights whichever layer
  is being read about.
- **The closing step reads the output the way the task means it.** A classifier's
  logits become the top classes with their probabilities. A model that scores
  every position in a sequence is recognised as such, and the last position's
  distribution is presented as the next token it would choose. A regression head
  keeps its numbers and says they are the prediction, not a score. Which reading
  applies comes from the Output layer, so this works for whatever is on the
  canvas rather than for one architecture.
- Token indices are reported as a range and a count of distinct values, never
  averaged — the mean of a set of token ids means nothing.
- A layer with no module of its own says its values were not captured, rather
  than showing a blank that reads as nothing having happened.

Tested on a small classifier, a sequence model and a regression head, and on the
GPT-2 block from the examples, which walks through in 23 steps.

## 1.34.0

**Run a batch and watch it happen.** A new **Run** tab, and a rail entry beside
Train.

A workflow engine can show tasks going green because they execute one at a time
and report back. A forward pass has the same shape — modules run in order, each
taking a measurable time and producing a definite tensor — so this is measured
with hooks on the generated model rather than animated from a guess.

- **The canvas follows the run.** Each layer takes a green border and a tick as
  the pass reaches it, with what it actually cost printed beside it. Layers not
  yet reached are dimmed.
- **Layers**: a table of every layer in execution order with its time, a bar
  showing its share, the shape it produced and the memory that holds. Clicking a
  row selects that layer on the canvas.
- **Timeline**: the same run as a Gantt, so a layer that dominates is obvious at
  a glance.
- **This run**: batch size, total time, the slowest layer and its share, total
  activation memory, parameters, and the output shape.
- **Timed after a warm-up.** Unwarmed, a small convolution reports several
  hundred milliseconds of one-off kernel setup and looks like the bottleneck it
  is not — on a test network that was 766ms against a true 0.26ms. Reporting the
  first number would send you optimising the wrong layer.
- A layer with no module of its own — an Add, a Flatten in some graphs — is
  listed as untimed rather than as taking zero, and never dropped from the
  table: a missing row reads as a layer that failed.

## 1.33.3

**One line between a panel and the canvas, and it is the one you drag.**

There were three. The panel drew its own border. The drag handle drew an amber
bar when you pointed at it. And between them sat a 5px transparent splitter,
through which the dark page background showed as a black rule — the app was not
drawing that line at all, it was a gap.

- The splitter is the divider now: it matches the canvas, carries a single
  hairline down its centre, and thickens to amber under the pointer or while
  being dragged. The panels no longer draw an edge of their own.
- The same for the horizontal splitter above a bottom-docked panel.
- Every gap in the layout is painted, so nothing can reveal the page background
  again.
- Dragging is unchanged and verified: the width follows the pointer and still
  clamps between 150 and 760.

## 1.33.2

- **A folded panel now leaves nothing behind.** The 26px strip that held a
  chevron was a second control for a job the rail already does — Layers and
  Files open the left panel, and Code, Maths, Train, Assistant or Checks open
  the right one. It also occupied room in exactly the state the fold exists to
  clear.
- **Asking for a tab reopens its panel.** Pressing Code in the rail while the
  right panel is folded now unfolds it rather than doing nothing, which is what
  removing its strip requires.

## 1.33.1

**Fixed: pressing Layers or Files blanked the whole canvas.**

The rail's click handler was bound to every button in the rail. The new Layers
and Files entries carry no `data-page`, so pressing one called
`showPage(undefined)`, which removed the display class from every page and added
it to none. With no page shown, the dark page background appeared where the
canvas should be — and because the palette was toggling correctly underneath, it
looked like the panel was coming and going at random.

- All seven rail handlers are scoped to entries that actually name a page.
- A test asserts none of them is bound to the whole rail, and that a palette
  entry never carries `data-page`. Verified against the broken version: it
  reproduces the empty screen exactly.

Nothing was wrong with the markup, the styling or the folding logic, which is
why it took a reproduction rather than a reading to find.

## 1.33.0

- **Layers and Files are entries in the left sidebar**, under Definitions with
  Canvas and Code, each carrying a chevron. Pressing one opens the palette on
  that section; pressing the one already showing folds it away, so the same
  control does both — which is what a chevron promises.
- The palette reads as part of the sidebar rather than a second column beside
  it: no border between them, and the rail entry stays lit while its section is
  open.
- Folding the palette any other way — its own chevron, its strip, a dock change —
  updates the rail entry too, so the two can never disagree about what is
  showing.
- Docking, resizing and folding are unchanged, and the test that holds all three
  together still passes.

## 1.32.1

- **The heavy black rule down each side of the canvas was a scrollbar.** Only
  the thumb had ever been styled, so the track fell back to the browser default —
  which on a machine set to dark mode is nearly black. The page now declares
  itself light and styles the track, the corner and the Firefox equivalent, so
  no control renders in a colour the app never chose.
- Panel edges are a hairline plus a soft shadow rather than a hard border, so
  the canvas reads as sitting under the panels rather than being fenced off.
- **The toolbar floats over the canvas**, top left, instead of occupying a band
  across the window — which puts the header on one line, as it should be.
- **Tabs read as tabs**: sentence case at 12px, light grey when idle, near-black
  and semibold with a blue rule when active.
- **Fixed while checking the above**: `applyLayout` redrew without reapplying
  the fold state, so re-docking or resizing a folded panel silently brought it
  back. Folding is part of the layout, and a test now holds docking, resizing
  and folding together.

## 1.32.0

- **Both side panels fold away.** A chevron in each panel's header collapses it
  to a 26px strip carrying the chevron that brings it back, so the canvas can
  have the window without the controls becoming unreachable. The right panel's
  tab row carries the same control at its left, where a tab strip usually does.
- The chevron points the way the panel will actually move: `«` for a panel on
  the left, `»` on the right, `▼` and `▲` when docked at the bottom. A folded
  panel no longer holds the bottom row open, and its splitter goes with it.
- Folding is remembered with the rest of the layout.
- **The canvas toolbar is a floating card** — rounded, shadowed, sitting over
  the canvas rather than as a bar across it, with the controls grouped by
  separators and the zoom shown as a number.
- A **home** button resets the view to the origin at 100%, separate from *fit*,
  which frames whatever is drawn.
- The active tab is underlined in blue rather than amber, which reads as
  selection rather than as a warning.

## 1.31.3

- **`GUIDE.md`** — what the app is, everything it can do, what is unusual about
  it, and a beginner's first half hour. Every figure in it was checked against
  the code rather than written from memory.

## 1.31.2

**Fixed: the repository box suggested exactly the address you wanted.**

Its placeholder read `https://github.com/karpathy/minGPT` — grey, so the field
was empty, but it looked filled in. Pressing Fetch then answered "paste a
repository address" about a box that appeared to contain one.

- The placeholder now reads *owner/name, for example karpathy/minGPT*, which
  cannot be mistaken for an entered value.
- **`karpathy/minGPT` works as typed**, without the address around it.
- The folder box had the same trap with `/path/to/project`; it now describes
  what to enter rather than showing something that looks entered.
- **A test rejects any placeholder that is a usable value** — no URLs, no
  paths. It found the folder box, which I had not noticed.
- The shorthand introduced a hole the same test caught:
  `github.com/onlyowner` parsed as a repository called `onlyowner` owned by
  `github.com`. Refused now, with a message saying what was missing.
- The hint says where the download lands (`data/github/`) and that the classes
  appear below.

## 1.31.1

**Fixed: Import fell through to the architecture dropdown when nothing was
chosen.**

With no class ticked and nothing pasted, pressing Import fetched resnet18 —
because the dropdown always held a value, so "nothing chosen" was not a state
the dialog could be in. The failure that surfaced was then about torchvision,
which had nothing to do with what the person was doing.

- The architecture list starts at **— none —**, so choosing one is a decision.
- Import considers every route before doing anything, and says which is missing:
  *"Press Fetch first, then tick the classes you want"* when a repository
  address is typed but not fetched, *"Tick at least one class"* when a scan is
  showing, and a plain list of the routes when nothing at all is filled in.
- **A missing package says how to install it**, naming the interpreter:
  `/path/to/.venv/bin/python -m pip install torchvision`. Anything else is
  passed through unchanged rather than dressed up.

## 1.31.0

**Import straight from GitHub.** Paste a repository address into the Import
dialog and press Fetch; it is downloaded, unpacked and scanned, and the classes
it holds appear in the same browser as a local folder.

- Accepts what people paste: `github.com/karpathy/minGPT`, the full https
  address, a `.git` suffix, or `/tree/<branch>/<folder>` to go straight to one
  part of a repository. Tries `main` then `master` when no branch is named.
- Downloaded once and cached under `data/github/`, so a second look is instant.
- Archive members whose paths point outside the unpack directory are skipped, as
  are symlinks — an archive can name anywhere on disk, and this one is coming
  from the internet.
- Downloading and reading run nothing. Execution happens only when you pick a
  class to import, which is the same rule as for a folder already on disk.

**A setup box**, because one expression is not a configuration. minGPT wants a
default config with half a dozen fields set on it before anything can be built.
Whatever the setup defines can be named in a row's argument box.

### minGPT, measured

`NewGELU` imports cleanly. `CausalSelfAttention`, `Block` and `GPT` build
correctly with the setup box and then refuse to trace, naming the reason: the
attention slices its mask with `self.bias[:, :, :T, :T]`, where `T` came from
another tensor. That is the same limit older GPT-2 code hits, and the same code
written with `F.scaled_dot_product_attention` imports without trouble.

## 1.30.3

The check added in 1.30.2 did its job and found the rest of the problem:
`.seeded` was **committed** in an earlier release, and adding a name to
`.gitignore` does not untrack a file already in the repository. So it would have
kept shipping.

- `release.sh` untracks workspace state before it tests and tags, so this cannot
  recur through inattention.
- The test's message now names the files and gives the command to fix them,
  rather than only reporting that something is wrong.

To clear it on a machine that has already committed one:

    git rm --cached .seeded && rm -f .seeded

## 1.30.2

**Fixed: the test added in 1.30.1 failed on any machine actually running the
app.**

It asserted that `.seeded` and `prefs.json` were not on disk. That is right for
a clean checkout and wrong for a working install, where those files are supposed
to exist — so the check reported a problem on precisely the machines that had
none.

It now verifies what it meant to: that such files are git-ignored and untracked,
and that the marker sits with the designs rather than at the project root.
Absence from disk was never the property worth testing; exclusion from the
release is. Verified with those files both present and absent.

## 1.30.1

**Fixed: MicroGo could not arrive, because the release said it already had.**

The file recording which examples a workspace has been given sat at the top of
the project, next to the source — so it was swept into the release archive.
Unpacking it overwrote the receiving machine's own record with mine, which
listed MicroGo as delivered. The app then correctly declined to deliver
something it had been told was already there.

- The marker lives in `saved/` now, beside the designs it describes, where a
  release cannot pick it up. An existing marker at the old location is moved
  automatically.
- It is git-ignored, along with the trained weights `play.py` writes.
- **A test asserts a release carries no workspace state**, checking both the
  files and the ignore rules — the packaging step was the only thing standing
  between my machine's state and yours, and it was not enough.

Verified against a workspace in exactly the state this broke: old marker, no
MicroGo. It arrives, the old marker is migrated, and an example deleted on
purpose still stays deleted.

## 1.30.0

**A micro AlphaGo: the rules, the search, the network — and an honest account
of what came out of it.**

- **`microgo.py`** is Go on a small board with the rules done properly:
  liberties, single and group capture, suicide refused, the ko rule, two passes
  to end, and Chinese area scoring with komi. Tested against positions worked
  out by hand.
- **PUCT search**, the AlphaZero kind: priors and a value from an evaluator,
  values negated up the tree, visit counts returned as the policy target.
- **`MicroGo`** is an example design — a convolutional trunk with residual
  blocks feeding a policy head over 26 actions and a value head, 129,589
  parameters, matching PyTorch exactly.
- **`python play.py`** runs self-play, trains on it, and reports games won
  against a baseline, every game scored by the rules engine.

### What actually happened

Self-play training **did not produce a stronger player**, and the reason is
measurable rather than mysterious. Against a random-move opponent the untrained
network won 74/100 and the trained one 18/100 — training made it worse.

The search is too weak to teach. At 40 simulations the visit counts over 25
legal moves have an entropy of 2.96 where uniform is 3.22; at 800 simulations it
is still 2.88. The policy target is very close to noise, and training a
reasonable initialization toward noise degrades it. AlphaZero's numbers are
hundreds of simulations per move and hundreds of thousands of games; this is
three orders of magnitude short, and the shortfall shows up exactly where the
theory says it would.

Two real bugs were found and fixed on the way, both of which would have made
things worse regardless of budget:

- **BatchNorm in a reinforcement-learning loop.** Positions within a self-play
  batch come from one game and are highly correlated, so the running statistics
  described nothing — and `eval()` then used them, meaning the network the
  search consulted was not the network that was trained. `ResidualBlock`,
  `PolicyHead` and `ValueHead` take a `norm` choice now (batch, group or none),
  and `MicroGo` uses group.
- **A policy that learned to pass.** Passing is legal in every position, so
  offering it at every node gave it prior mass everywhere, and the greedy policy
  passed on move one. The search now offers it only when there is nothing else
  to play — which is also when a person would consider it.

The machinery is verified. The player is not strong, and this says so.

## 1.29.1

The Code tab shows the whole generated file — every sheet, every class — because
that is what you would save and run. It does not change per layer, and there was
nothing to say so.

- **Selecting a layer now jumps to its line** when the Code panel is open, the
  way the Layer tab's *Show in Code* button always did. Selecting another layer
  moves to that one.
- **The header says where you landed** — `line 13 in Block`, `line 57 in Model` —
  because a workbook generates several classes and a line number alone does not
  place you.
- Verified across the MicroLean design: 21 of its 23 block layers locate their
  line, the two that do not being Input and Output, which have no constructor.

## 1.29.0

**A micro proof assistant, and a network that learns to drive it.**

Lean itself is not a neural network — a trusted kernel, an elaborator,
dependent types and a tactic framework cannot be made of layers, and pretending
otherwise would be the wrong answer to the question. What *is* learnable is the
part a prover cannot do alone: choosing the next step. That is what this adds.

- **`microlean.py`** is a small proof kernel over equational logic: terms,
  twelve axioms, one-way matching, rewriting at a position, and `check`, which
  replays a proof and decides whether it holds. It is the only thing in the
  project that decides truth, and it does not trust the model.
- **A tactic space of 84** — twelve rules by seven positions — so every
  prediction is a legal thing to attempt and the head is an ordinary classifier.
- **Theorems are generated by walking backwards** from a random term, which
  guarantees a proof exists and hands you that proof as the label. Every one is
  verified before it is used for training.
- **`microlean` is a dataset** in the Train tab: proof states in, tactics out.
- **`MicroLean` is an example design**: a three-block transformer built from the
  app's own layers — Embedding, LearnedPositions, RMSNorm, Split, Transpose,
  Attention — 609,620 parameters, matching PyTorch exactly.
- **`python prove.py`** trains it and reports proofs the kernel accepted.

On theorems that never appear in training, after six epochs:

| | 1–3 steps | up to 5 steps |
|---|---|---|
| random policy | 3/120 (2%) | 3/120 (2%) |
| trained policy | 119/120 (99%) | 114/120 (95%) |

**The first measurement was wrong and worth recording.** A differently-seeded
sample scored 120/120, which was too good. It shared **32%** of its theorems
with the training set — the reachable space is small enough that independent
seeds collide. `corpus` takes an `exclude` set now, the numbers above are from
genuinely disjoint theorems, and a test asserts that naive sampling still
overlaps, so the guard cannot quietly stop being needed.

## 1.28.2

**Fixed: "will not trace" was shown for every kind of failure.**

A class that was never given its config got the same badge as one whose
`forward` genuinely cannot be traced. Only the first is the user's to fix, and
it is fixed by typing in the box on the same row — so the label was sending
people to look at the wrong thing entirely.

The badge now says which happened: **needs arguments**, **cannot be traced**,
**import failed**, **shapes unresolved** or **not found**, with the full reason
on hover. A class that needs a config and has not been given one shows its box
in amber before you press anything.

## 1.28.1

- **The import dialog resizes.** Drag the corner grip to make it as large as the
  window allows; the class list and the source preview both grow with it, so a
  38-line class can be read without scrolling in a strip.
- **Drag it by its header** to move it out of the way of the canvas behind.
- **The split between the list and the source is draggable**, for when the
  source is what you are reading rather than the names.
- The size, position and split are remembered with the rest of the panel layout.
  A size remembered on a large screen is clamped when the dialog opens on a
  smaller one, rather than opening off the edge.
- **Fixed: the argument boxes stretched across the whole row**, squashing every
  class name to a single letter. The dialog's generic field rule sets every text
  input to full width and outranked the class on those boxes.

## 1.28.0

Scanning a model library returns hundreds of classes, so the Import dialog is a
browser now rather than a list.

- **The dialog is 920px wide** when importing, with a layered shadow — a tight
  contact shadow, a mid one and a wide soft one — instead of a single heavy
  drop, and a slight blur behind it.
- **A filter** across every class found. Scanning the whole `transformers`
  models tree finds 691; typing `MLP` narrows it immediately.
- **Hover a class and see it**: its `__init__` signature, its docstring, how many
  lines it is, its methods, and the source itself with syntax highlighting. Read
  by syntax tree, so the preview ends where the class ends.
- **A Try button per class.** Most classes in a library will not trace, and
  finding that out should not mean committing to an import. Try reports layers,
  opaque nodes and parameter count on success, and the specific reason on
  failure.
- Classes needing constructor arguments get a box on their row, and those
  arguments are evaluated **where the class lives** — so `LlamaConfig(hidden_size=256)`
  resolves without you spelling out the import.

**Two fixes that made the above work at all:**

- A file inside an installed package is now imported by its dotted module name,
  so its relative imports resolve. Every `transformers` module failed with
  "attempted relative import with no known parent package" before this.
- Verified against the real library: `LlamaMLP`, `Qwen3MLP` and `DeepseekV3MLP`
  all import as 7 layers with nothing opaque and 393,216 parameters exactly.

## 1.27.3

**Fixed: scanning a folder inside a virtual environment read nothing.**

The scanner ignores `.venv`, `site-packages`, `node_modules` and the like so
that pointing it at a project root does not crawl into the environment. It
judged the whole absolute path, so a folder that merely *sat* inside one had
every file skipped — "Read 0 files and found no nn.Module classes", with nothing
to say why.

Those names are now matched only *below* the folder you gave. Pointing
deliberately at a library inside a virtual environment works; pointing at a
project still leaves its environment alone. Both are tested.

## 1.27.2

**Fixed: the Import dialog's Scan button ran the wrong scanner.**

Two functions were called `scanFolder` — the one that reads Python files for
model classes, and an older one that counts images in a training dataset folder.
The second definition replaced the first, so pressing Scan with a path typed
into the Import dialog read a different, empty field and answered "Type a folder
path first".

- The code scanner is `scanCodeFolder` now; the dataset one keeps its name.
- **A test that no two functions on the page share a name.** Every existing
  check passed on this bug, because nothing was undefined — the wrong thing was
  defined twice, which is invisible to a check for missing definitions.

## 1.27.1

`doctor.py` now answers the question behind "but I installed it".

- It names **which interpreter it checked**, and says so explicitly when that is
  a virtual environment — where anything installed outside does not count.
- When a package is absent, it looks for it on the other interpreters on the
  machine and reports **"it is installed for /usr/bin/python3 — but not here"**,
  which is almost always the real situation.
- Install lines use `<that interpreter> -m pip install`, so the packages land
  where the check looked rather than wherever `pip` happens to point.

## 1.27.0

- **`python doctor.py`** reports what this machine has and what each thing
  unlocks — Python version, the three packages the server needs, and the
  optional ones with a plain statement of what is lost without each. Nothing is
  fatal except the first three, so it describes rather than alarms.
- It also reports what torch can train on (CPU, CUDA, Apple GPU), how many model
  families the installed `transformers` makes readable and the exact path to
  scan them from, whether the storage directories are writable, free disk space,
  and which accounts exist.
- Tested with the optional packages hidden as well as present, because a check
  that has only ever seen a working machine is not a check.

## 1.26.1

Tested against the real Hugging Face `transformers` library rather than
reimplementations of it, which changed some of what 1.26.0 claimed.

**Confirmed against library code**, with parameter counts matching exactly:
`LlamaMLP`, `Qwen3MLP`, `DeepseekV3MLP`. `LlamaRMSNorm` and `DeepseekV3RMSNorm`
import with nothing opaque, and the parameter check correctly reports their
learned scale as belonging to no layer.

**Confirmed as out of reach**: every attention module in the library, and
`MixtralSparseMoeBlock`. Their `forward` takes `**kwargs`, which `torch.fx`
cannot trace through. Wrapping them does not help — the same pattern appears
inside, which I found by trying it.

- **Refusals now name the obstacle** instead of offering one generic guess.
  A length taken from another tensor, more than one required tensor argument,
  and a variadic signature are three different problems, and only some have a
  way round. Each says which one it hit.

## 1.26.0

Work on importing larger language models, prompted by asking whether something
like DeepSeek could be analysed. Measured rather than assumed, on faithful
implementations of the pieces that make those models distinctive.

**What now imports cleanly**

- **Multi-head latent attention** — the low-rank KV compression DeepSeek-V2
  introduced — comes through with nothing opaque: 17 layers, shapes resolved.
- **SwiGLU** feed-forwards: 7 layers, nothing opaque.
- **RMSNorm** written by hand as `x * rsqrt(x.pow(2).mean(-1)) * weight` now
  resolves, via three new layers: `RMSNorm` itself for building with,
  `Elementwise` (pow, rsqrt, sqrt, exp, log, abs, neg) and `Reduce` (mean, sum,
  max, min over an axis). A whole dense block — norm, latent attention, SwiGLU,
  residuals — imports as 32 layers with nothing opaque and runs.
- Fixed: `mean` was being read as global average pooling even when given an
  explicit axis, which is a different operation entirely.

**What is now refused rather than misdrawn**

A mixture of experts cannot be honestly drawn as a fixed graph. `torch.fx`
unrolls the loop over experts, so all of them appear as though all of them run —
and the parameter count comes out at 158,613,504 for a model holding 89,411,584.
The diagram is not wrong about the code; it is wrong about the model, which is
worse.

- Operations that route at run time — `topk`, `where`, `scatter`, `gather`,
  `nonzero` and others — are recognised, and an import containing them says
  plainly that every branch is drawn as though it always runs.
- **Imports now check their own parameter count** against the model's. A gap
  means a learned tensor is used in plain arithmetic rather than through a
  layer, so it belongs to no node — that is now reported with the exact
  difference instead of quietly undercounting.

## 1.25.1

**Fixed: the GPT2 model sheet drew almost nothing.**

It was an error, not a slow render. The continuation label on a Subgraph node
read a variable declared later in the same function — `Cannot access 'inset'
before initialization`. Rendering stops at the first exception, so the first
block came out as an empty white box and the remaining sixteen layers never
drew at all: arrows pointing at nothing, with stale shape labels left over from
the previously rendered sheet.

Nothing was wrong with the design, the analysis or the generated code. Only the
drawing.

- The label moved below the declaration it depends on, and now replaces the
  node's subtitle rather than being an extra line.
- **A test that renders a real sheet.** It drives the page's own `render()` over
  the GPT2 model sheet in Node and asserts every layer produced a title.
  Verified against the broken version: it fails with the exact ReferenceError
  and reports 2 of 16 layers drawn.

That last part is the point. Every existing check passed on the broken build —
they tested the analysis, the code generation and the parameter counts, all of
which were correct. Nothing tested that the canvas actually drew.

## 1.25.0

- **Open is a list you click.** It was a browser prompt that showed you the
  names and then made you type one of them into a box, which is a strange thing
  to ask of someone who is looking straight at the list.
- Each row shows the design, how many versions it has and when it was last
  saved. Designs with more than one version get a version selector on the row,
  so an older one can be opened without a second dialog.
- Search filters as you type; arrow keys move; Enter opens; Escape closes;
  clicking outside closes.
- Delete is on the row, behind a hover, rather than being a separate flow.
- An empty workspace offers the example designs as a button rather than a
  yes/no question.
- Opening a workbook restores its sheets properly — the old handler predated
  sheets and would have flattened a multi-sheet design like GPT2 to whichever
  arrays happened to be at the top level.

## 1.24.1

**Fixed: GPT2 would not have appeared for anyone already using the app.**

Seeding recorded a single "this workspace has had the examples" flag, so a
workspace set up when three examples existed never received a fourth. GPT2
shipped in 1.24.0 and was invisible to every existing account — which is most of
the point of shipping it.

- The marker now records **which** examples have been delivered, not merely that
  some were. Anything newly shipped arrives; anything deleted stays deleted,
  because the record is of what has been offered rather than what is present.
- Old markers are understood: for those, whatever is in `saved/` is taken as the
  record, which is correct — at that point the only way an example could be
  there is that it was delivered.
- Delivery happens when the design list is opened, so it reaches accounts that
  already existed rather than only new ones.

## 1.24.0

**GPT-2 ships as an example design.** Open `GPT2` and it is there as a workbook:
the transformer block on one sheet, imported from real code, and the model on
another — embeddings, twelve `block` references, final norm, language-model
head. 163,037,184 parameters, which is what PyTorch reports for the same
architecture, and the generated file runs.

- **A `LearnedPositions` layer**, since attention is blind to order and GPT-2's
  learned position table had no equivalent here.
- Select any layer in the block and the Maths panel derives it with GPT-2's own
  numbers: attention showing √64 ≈ 8, the 12 × 64² = 49,152 scores held at once,
  the quadratic cost of doubling the context.

### A correctness bug this found, and fixed

Reconstructing `q, k, v = t.split(n, dim=2)` gave **all three branches piece
zero**. fx models that line as one split followed by three getitems, and the
importer emitted the Split when it saw the split — so every branch took index 0.
The shapes were right. The parameter count was right. The network computed
something else entirely.

Splits are now recorded and a node emitted per selection, carrying the index it
actually takes. Two tests came out of it: one asserting the branches take pieces
0, 1 and 2, and one that loads an original model's weights into the
reconstruction and compares outputs — because matching shapes is not the same as
matching behaviour. On the GPT-2 block the difference is now exactly zero.

## 1.23.0

**Transformer blocks import cleanly.** A GPT-2 block, written the way nanoGPT
writes it, now arrives as 21 layers with nothing opaque and every shape
resolved — 7,087,872 parameters, matching PyTorch exactly.

Before this it was 26 nodes with 11 of them marked "no layer equivalent", which
told you nothing about the architecture.

- **Shape bookkeeping is no longer drawn.** `B, T, C = x.size()` and
  `C // self.n_head` are arithmetic the author does in order to reshape. They
  were appearing as layers, burying the architecture. They are tracked so they
  can be left out rather than guessed at.
- **Pass-through operations are elided** — `.contiguous()`, `.detach()`, `.to()`
  add a node and say nothing.
- **Three new layers for what was left**: `Transpose` (swap two axes),
  `Split` (cut into equal pieces, which is how one projection becomes Q, K and
  V), and `Attention` (`softmax(QKᵀ/√d_k)V` itself, holding no weights — the
  projections around it hold them). All three have full entries in the Maths
  panel.
- **Reshape targets are measured, not reconstructed.** The import now runs one
  example through the traced model and reads the real shape of every
  intermediate, so `view(B, T, h, C // h)` becomes `[64, 12, 64]` rather than a
  guess.

### What still cannot be imported

A model whose `forward` slices by a traced value — the classic
`att.masked_fill(self.bias[:, :, :T, :T] == 0, -inf)` in older GPT-2 code —
cannot be traced into a graph at all, and says so. The same model written with
`F.scaled_dot_product_attention` imports perfectly. That is a property of
`torch.fx`, not a limitation this app can wish away, and the refusal names the
reason.

## 1.22.2

- **Maths is in the sidebar**, under Definitions beside Canvas and Code. It was
  reachable only from the right panel's tab strip, which is a lot of tabs to
  scan. Grouped with the design rather than with Status, since it explains what
  the network does rather than reporting on its condition.

## 1.22.1

**Fixed: `mathbook.py` would not parse on Python 3.11, so the server would not
start at all.**

Backslashes inside an f-string expression — `f"{'\u00d7'.join(parts)}"` — only
became legal in Python 3.12 (PEP 701). I wrote the maths panel on 3.12, where it
imports fine. On 3.11 it is a `SyntaxError` at import, which takes the whole
application down before it serves anything.

- Four of them, all in `mathbook.py`. The escapes are named constants now and
  the shape formatting went into a helper. The panel's output is unchanged.
- **A test that catches this whichever version runs it.** It walks the syntax
  tree of every module looking for backslashes inside f-string expressions, so a
  3.12 machine can still find a mistake that only breaks 3.11. Verified against
  the broken file: it fails and names the file, line and expression.
- Also swept for other 3.12-only syntax — PEP 695 generics, `itertools.batched`,
  same-quote nesting in f-strings. None present.

`README` now states the minimum as Python 3.11.

## 1.22.0

**A Maths tab.** Select any layer and see what it actually computes — with this
network's numbers in it, not a textbook's.

Four parts, for every layer:

- **The equation**, in the notation the literature uses.
- **What each symbol is**, bound to this node: not "W is the weight matrix" but
  "W is 64 learned filters, each 3×3×3".
- **The arithmetic worked through.** Not `1,792 parameters` but
  `(C_in/g)·k²·C_out + C_out = 3×9×64 + 64 = 1,792`, and
  `⌊(32 + 2 − 2 − 1)/2⌋ + 1 = 16` for the output size. You can see where every
  number came from, which is the difference between reading a result and being
  able to change it.
- **Where the freedom is** — what can be varied and what varying it does to the
  mathematics. Dilation widens the receptive field at no parameter cost; groups
  divide the parameters and at g=C_in become a depthwise convolution;
  factorising W ≈ UV is cheaper below a rank this panel computes for you.

**An animated diagram per operation family**, drawn rather than illustrated: a
convolution window walking the input while output cells fill behind it, a batch
of activations sliding to zero mean, the actual curve of whichever activation
you picked with a point travelling along it, an attention score matrix filling
in, a lookup table returning one row.

Covers convolution, pooling, dense, normalization, activation, attention,
recurrent, embedding, dropout, merges and reshapes. **A layer whose mathematics
is not written up says so** rather than producing something plausible — that
seemed the only honest option for a panel meant to be trusted while you tweak.

## 1.21.0

- **Every account starts with the example designs.** They used to live only in
  the first account's workspace, so anyone registering afterwards arrived at an
  empty app. They are shipped assets now, in `examples/`, copied into each new
  workspace when it is created.
- **Copied once, at registration.** Deleting them is a decision, not an accident
  to undo on the next sign-in, so a workspace that has been seeded is never
  seeded again.
- **Asking for them back is easy.** Opening a design in an empty workspace
  offers to add them, and `POST /api/examples/restore` does it directly.
  Restoring skips any name already present, so it can never overwrite your own
  work — verified with a design saved under an example's name.

## 1.20.1

**Fixed: signing out looked exactly like losing everything.**

Nothing was ever deleted. The page still loaded, but every API call answered
401, so the app drew itself with no layers, no designs and no projects — and
said nothing about why. That is an alarming thing to show someone about their
own work.

- A missing or expired session now shows the sign-in box over a locked page
  instead of an empty one, and says plainly that the designs, runs and studies
  are still on disk.
- Every API call goes through one interception point, so a session that expires
  mid-session raises the sign-in box rather than quietly blanking the screen.
- Startup stops before loading anything when there is no session, rather than
  firing a dozen requests that cannot succeed.
- The sign-in box has no close button when there is nothing behind it to return
  to.

**`accounts.py`, for managing accounts from the command line** — including the
case this release exists for, being unable to get back in:

    python accounts.py list
    python accounts.py passwd <name>     forgotten password
    python accounts.py remove <name>     keeps their workspace
    python accounts.py off               removes every account

Turning accounts off leaves every workspace on disk and reopens the shared one.
Whoever runs the server can already read everything it stores, so a reset here
costs nothing and being locked out of your own designs costs a lot.

## 1.20.0

**A scanned folder stays browsable**, and **accounts keep one person's work
separate from another's**.

### Project files

- The left panel has a **Files** tab beside Layers. After scanning a folder, its
  tree stays there: directories, files, and a chip for every `nn.Module` found
  in each one. Files that would not parse are marked rather than hidden.
- Click a filename to read its source in the code panel, with highlighting.
  Reading never runs anything — only importing a class does.
- Click a model chip to import that class straight onto a new sheet. Classes
  needing constructor arguments ask for them.
- Reading is confined to the scanned folder: a path that climbs out of it is
  refused.

### Accounts

- **Optional.** With none registered the app behaves exactly as before, on the
  workspace it always used. Registering the first account turns authentication
  on, and that first account inherits the existing designs, runs and studies
  rather than hiding them.
- Each further account gets its own designs, runs, studies and panel layout.
- Passwords are hashed with scrypt and a per-account salt. Changing a password
  signs out every other session.
- **What this is not.** Accounts separate users from each other, not from the
  machine. Importing code, importing a folder, and the blocks and recipes
  folders all execute Python by design — that is what they are for — so any
  account that can reach them can run code as this process. This belongs on a
  network you trust, and the sign-up screen says so rather than leaving it to be
  assumed.

Two bugs found while building this, both the same shape and both silent: the
account was first bound in middleware, then in a synchronous dependency, and in
each case every account resolved to the same workspace. Starlette runs
middleware's `call_next` in a separate task and FastAPI runs sync dependencies
in a worker thread, so a context variable set in either is invisible to the
endpoint. It is an async dependency now, and a test asserts that, because the
failure produced no error — just quietly shared data.

## 1.19.0

Multi-file projects arrive as multi-sheet workbooks.

- **Scan a folder.** Import → *Scan a folder of Python files* lists every
  `nn.Module` in a project — class, file, line, and how many constructor
  arguments it needs. Discovery reads syntax trees only; nothing runs until a
  class is actually picked, and a file whose import would explode cannot hurt
  the scan. Classes needing arguments take them as they would in code
  (`width=64`). Modules import with their package on the path, so the relative
  imports between a project's files resolve the way they do when the project
  runs.
- **Sheets, tabbed like a spreadsheet**, in a strip at the bottom of the canvas.
  Click to switch, double-click to rename, right-click to make a sheet the
  model, `+` for a new one. Each picked class from a folder scan becomes its own
  sheet.
- **One sheet can stand on another.** A `Subgraph` node references a sheet by
  name; the node carries *↪ continues on "stem"* and double-clicking it opens
  that sheet. Shapes flow through the reference, so the parent sheet knows what
  comes back out.
- **The reference is real, not decorative.** A referenced sheet is generated as
  its own `nn.Module` class and the parent instantiates it — a class per sheet,
  the way the code would be written by hand. Verified: the generated two-sheet
  model runs, and its parameter count matches the canvas exactly. Renaming a
  sheet renames every reference to it; deleting a sheet something references is
  refused and says which sheets those are.
- Sheets nothing references are kept in the workbook but stay out of the
  generated code and the parameter total — a class nothing constructs is dead
  code.
- Sheets referencing each other in a circle are refused, with the circle named:
  the generated code would not terminate.
- Old flat saves still open; a one-sheet workbook saves flat, so nothing about
  existing designs changes shape.
- Five tests, including one that plants a booby-trapped file to prove scanning
  executes nothing.

## 1.18.0

- **Paste PyTorch source and get a diagram.** The Import dialog takes code now,
  alongside a torchvision name, an `.onnx` file or a `.pt`. Paste a class that
  subclasses `nn.Module`, or a variable holding one — `model = nn.Sequential(...)`
  works. `torch`, `nn` and `F` are already in scope.
- It runs the code to trace it, which is the only way: no static reader can tell
  you what `forward` does. Same trust assumption as the blocks and recipes
  folders, and the dialog says so.
- Refusals explain themselves: code that does not run reports the syntax error,
  code with no `nn.Module` says what to paste instead, and a class needing
  constructor arguments says to assign one to a variable.
- Fixed while testing this: `F.max_pool2d` and `F.avg_pool2d` were coming in as
  opaque stubs, because the tracer only recognised pooling as a module. The
  functional forms are at least as common in real code. A two-convolution network
  written with them now imports with no stubs at all.

## 1.17.0

A **Studies** page: agents that run experiments for you.

Worth being precise about the word. A workflow tool's agentic tasks orchestrate
calls to external AI services — chat completions, embeddings, MCP tools. Those
are not layers: they are not differentiable, carry no tensor shape, and nothing
downstream could consume them. The automation this app was actually short of is
different, and it is this: somebody still had to sit there changing one number
and pressing Train.

- **Hyperparameter sweep** — the same network trained across learning rates,
  batch sizes and optimizers.
- **Architecture search** — wider, narrower and more regularized versions of the
  network, each trained and ranked. The final head is left alone, because the
  number of classes is not a hyperparameter.
- **Try the review's fixes** — takes what `review` found, applies each fix on its
  own, and trains them beside the network as drawn, so you learn which of them
  actually helped rather than assuming. On a test network it ranked adding
  dropout above adding batch norm, and both above leaving it alone.
- Variants that would not build are discarded during planning, before anything
  is trained.
- **Every trial is an ordinary run**: it appears in the run history, writes
  checkpoints, and can be reopened. The study adds a leaderboard over the top,
  and *open* puts any variant on the canvas.
- Studies persist to `studies/`, so a leaderboard survives a restart.
- Three tests, including one asserting every proposed variant builds and one
  that width search never resizes the head.

## 1.16.0

- **A quick-add picker anchored to the `+` you pressed**, rather than a list in
  the middle of the window. Twelve tiles for the layers people reach for most,
  a search box, and *All layers* to open the full set grouped by category. It
  flips to the other side of the button when it would run off the edge.
- **Each tile carries a drawn glyph** — a grid for convolution, stacked bars for
  dense, a step for an activation, a parallelogram for shape surgery. Drawn as
  inline paths rather than an icon font, and there is a test that every category
  in the registry has one, so a new category cannot ship with blank tiles.
- The picker only offers layers that can go where you are putting them: no
  Outputs or runtime blocks inserted mid-chain, though both are offered when
  appending at the end.
- Arrow keys move through the tiles, Enter places one, Escape closes.
- **Layered shadows** on every node shape — a tight contact shadow plus a soft
  ambient one, and a stronger pair on hover. The single flat shadow read as
  pasted-on.

## 1.15.1

- **Fixed: the status strip was covering the bottom of the side panels.** It is
  30px tall and was pinned to the bottom of the whole page rather than to the
  canvas, so it lay across the last 30px of anything docked beside it. That
  buried the assistant's input box, and the end of the palette with it. It now
  lives inside the canvas and spans only the canvas. The minimap moved up to
  clear it.
- Two tests: one asserts nothing pinned to the page edge sits outside the
  canvas, the other that the assistant's log can shrink and its input bar
  cannot. Verified against the broken layout — the first fails on it and names
  the culprit.

## 1.15.0

An **Assistant** tab, and an honest account of what it is.

Theirs is backed by a language model. This one is not — the MiniGPT in this app
is an 805,000-parameter character model and could only produce fluent nonsense
about a network. So the assistant is rule-based: it matches a small set of
phrasings exactly, and says so when it does not recognise something rather than
guessing.

- **It edits the graph.** `add dropout after the activation`, `remove the
  flatten`, `set units to 64 on linear_1`, `freeze conv2d_2`, `rename linear_1
  to head`, `note on conv2d: widened for the tiles`. Edits come back as a whole
  graph, so the change appears on the canvas and Cmd+Z undoes it like any other.
- Layers resolve by label, by type, or by the name in the generated file — which
  is what you actually read off a node.
- **`review` finds real problems**, by inspection rather than opinion. Two Linear
  layers with no activation between them compose to a single linear layer. A
  Flatten of a 32×32×32 map hands the next Linear 8,388,608 weights, and the
  message says what GlobalAvgPool would cost instead. A convolution going
  straight to its activation with no normalization. A spatial map already at 1×1
  with convolutions still below it. Everything frozen, so training would change
  nothing. A single value arriving at a classification Output.
- It refuses settings a layer does not have, and lists the ones it does.
- **Optional model.** Set `ASSISTANT_API_KEY` and anything it does not recognise
  is forwarded to an Anthropic-compatible endpoint with a summary of the graph.
  Without it, no pretending.
- Two more tests, 60 in total.

## 1.14.0

The Code tab was a dark block of unstyled text. It is a viewer now.

- **Light background**, matching the canvas beside it. Reading code against one
  background and a diagram against another is tiring.
- **Line numbers** in a gutter.
- **Python syntax highlighting** — keywords, strings, comments, numbers,
  decorators, `self`, and the names in `def` and `class` lines. The file is
  tokenised in one pass before being cut into lines, so a docstring stays a
  single string token across all eleven of its lines rather than falling apart
  at the first newline.
- **A map of the whole file** down the right edge: one bar per line, its width
  the line's length, its indent the code's indent, its colour what the line
  mostly is. The current viewport is marked, and clicking jumps there.
- Jumping from a layer's *Show in Code* highlights the line and scrolls to it.
- Everything is HTML-escaped, so a `<` in the generated code stays a `<`.

## 1.13.0

The Layer tab listed parameters and little else. Three things it now does, each
the working counterpart of something in a task editor rather than a decoration.

- **Test layer.** Builds the selected layer on its own, pushes a tensor of the
  right shape through it, and reports what came out: actual shape, parameter
  count, time and dtype — and whether that agrees with what the canvas
  predicted. The canvas computes shapes arithmetically; this checks the
  arithmetic against PyTorch, per layer, with your settings.
- **Reference.** Core layers link straight to their `torch.nn` documentation
  page. Blocks link to their source file instead, since they have no PyTorch
  page.
- **Freeze this layer.** The weights keep their values and the optimizer leaves
  them alone. The generated code emits the `requires_grad_(False)` loop, the
  header count drops to the trainable total, and the panel says how many
  parameters were parked. Verified against PyTorch: canvas and framework agree
  on the trainable count.
- The panel header carries the layer type, so what you are editing is stated
  rather than inferred.

## 1.12.0

- **Seven node shapes, mapped to flowchart convention** rather than chosen for
  variety. A circle is a terminator, so Input and Output are circles. A diamond
  is a decision, so merges are diamonds. A parallelogram is the data symbol, so
  Flatten, Reshape and Permute — which reinterpret the same values — are
  parallelograms. A rectangle with side bars is a predefined process, so every
  plug-in block gets one. A stadium is a simple step, so activations are pills.
  A hexagon is preparation, which suits a runtime component. Everything else is
  an ordinary process rectangle.
- **Drag the whole graph from anywhere.** The hand tool in the toolbar turns it
  on, holding space turns it on while held, and the middle mouse button always
  pans. Because layers here are individually draggable — unlike a workflow
  editor, where the layout is automatic — this had to be a mode rather than the
  default, or you could never move a single layer again.
- The pan handler captures, so a node never starts moving when you meant to move
  the canvas.

## 1.11.0

You could not see what "Add this layer" was doing, because the Projects page
covered the canvas. That made the guided build useless — the whole point is
watching shapes resolve as each layer lands.

- **The guided build moved to a Guide tab beside the canvas.** Press *Build step
  by step* on a project and you are taken to the canvas with the plan in the
  right panel. Each press places the next layer, selects it, and the canvas is
  in front of you the whole time.
- **Bulk import.** *Add all layers* brings the whole plan in at once. Every step
  has a checkbox, so *Add selected* brings in just the ones you ticked — take
  the backbone and head from a transfer-learning project and skip its dropout,
  or lift the aggregator out of the pathology project.
- **Keep what is already on the canvas**, so a project's layers can be appended
  to a network you are already building rather than replacing it.
- Selecting a project no longer clears your canvas. Nothing is touched until you
  choose how to bring it in.
- *Add the rest* in the Guide finishes a build you started stepping through.
- Stepping and bulk import share one placement routine, so the same plan gives
  the same graph either way. A selection that skips a step drops the connections
  that would have dangled rather than leaving broken edges.

## 1.10.1

**Restores the Projects, Runs, Chat and Import pages, which were dead since
1.8.0.**

Removing the bottom drawer, I replaced a span of the script bounded by two
comment markers. Four whole sections sat between them and went with it. The
markup survived, so every page still rendered its shell and every other test
passed — but clicking Projects, Runs or Chat called a function that no longer
existed, and Import did nothing. That state shipped in 1.8.0, 1.8.1, 1.9.0 and
1.10.0.

- All four sections restored and brought up to the current layout: the guided
  stepper places layers along whichever direction the canvas is flowing, and the
  Train shortcut uses the side panel rather than the drawer that no longer
  exists.
- **Two new tests that would have caught it.** One asserts every page and panel
  entry point is defined; the other reads `PAGE_SETUP` and checks each page's
  loader points at a real function. Verified against the broken build — both
  fail on it, naming the missing functions.

## 1.10.0

- **Panels dock where you want them.** Each panel header carries three controls
  for left, bottom and right. Put the palette along the bottom and give the
  canvas the full width, or stack both panels on one side. Two panels docked to
  the bottom share that row.
- **Everything is resizable.** Drag the seam between a panel and the canvas, or
  the seam above the bottom row. Panels clamp between 150 and 760 pixels so a
  drag cannot lose one off the edge.
- **The arrangement is saved on the server**, not in the browser, so it belongs
  to the project rather than to the machine that opened it. A corrupt
  preferences file reads as empty rather than breaking the app.
- The right panel header names the tab you are looking at.

## 1.9.0

The canvas gets a vocabulary of shapes, and a direction.

- **Shape carries meaning.** Input and Output are circles — entry and exit
  terminals. Merges (Add, Concat, Multiply) are diamonds on a grey pad, because
  they are where paths join. Runtime blocks are dashed hexagons, since they sit
  outside `forward()`. Ordinary layers stay cards. Previously everything was the
  same rectangle, which meant the drawing carried no information the labels did
  not already.
- **A `+` on every node's outgoing port.** Click it to add the next layer, drag
  it to wire by hand. Combined with the `+` already on each wire, a stack can be
  grown without touching the palette.
- **Horizontal flow.** A toolbar toggle lays the graph left to right instead of
  top to bottom: ports move to the sides, wires curve horizontally, and Tidy
  arranges along the new axis. Deep graphs wrap into bands either way.
- **A ruled grid** replaces the dot field, at two levels — fine every 26px,
  heavy every 130px. A toolbar button cycles it through full, half, quarter and
  off.
- **Arrowheads** on every wire, so direction reads without tracing the curve.
- Bounds, minimap, marquee selection, guided steps and insertion all measure
  both dimensions now, since nodes are no longer one size.

## 1.8.1

Fixes a stylesheet I broke in 1.8.0, and takes the chrome closer to the workflow
editor it is modelled on.

- **Fixed: the page was unstyled below a point.** Tidying dead CSS in 1.8.0, I
  filtered by "lines starting with X", which kept the opening line of multi-line
  rules and threw away their bodies and closing braces. One unbalanced brace
  makes a browser discard every rule after it, so the Import dialog rendered
  inline as a dark slab and the canvas disappeared. Three tests now guard this:
  balanced braces, no empty rules, and no script reference to an element nothing
  creates.
- **Header is two rows**: breadcrumb, name and actions on top; a canvas toolbar
  beneath with zoom readout, fit, tidy, routing, snap, minimap, undo and find.
  The floating zoom buttons over the canvas are gone.
- **The design name is the page title**, editable in place, with the version
  selector beside it.
- **Sidebar is named rather than iconic**, grouped into Definitions, Executions
  and Status — the sections are what the app does, so they should be readable.
- Header chrome is light to match the canvas, with the primary action in blue.

## 1.8.0

The layout had two competing panel systems — a bottom drawer *and* a right
panel. The drawer opened over the canvas, and on a laptop the Build project list
was clipped off the bottom of the window with its button half out of view. That
was a layout bug, not a matter of taste.

- **The bottom drawer is gone.** One full-height right panel does the work, the
  way a workflow editor arranges it.
- **Right panel widened to 390px** and gained tabs: Layer, Network, Code, Train,
  Needs. Code and training now live beside the canvas instead of underneath it,
  so you can watch shapes resolve while reading the file they generate.
- **The rail switches pages, not drawers.** Design shows the canvas; Build,
  Runs, Chat and Extend take the full width, which is what the project browser
  and the run history actually needed.
- **Status strip** along the bottom of the canvas: green when the graph
  resolves, red with the first problem when it does not, and a details toggle
  for the rest. Always visible, never covering anything.
- The training panel stacks vertically to suit a column rather than a wide
  drawer.

## 1.7.0

Definitions and executions, separated the way a workflow tool separates them.

Designs were already versioned, but training runs were in-memory only: lost on
restart, tied to nothing, with no history. A run is now a record.

- **Every training run is written to `runs/`** as it happens, pinned to the
  design name and version that produced it, and carrying a full copy of that
  design.
- **Runs tab** on the rail: every execution, newest first, with status, epochs,
  training loop, dataset, best objective and duration. Click one for its loss
  curve, its full configuration, its checkpoints, and anything reported during
  the run.
- **Open this design** on any run restores the exact graph it used, so a result
  from last week can be reproduced rather than reconstructed from memory.
- Runs that fail are recorded too, with the reason. A run that could not start
  because the dataset was not configured is more useful in the history than
  absent from it.
- Records survive a restart, which is the point.
- Fixed while testing: the record was written *after* the event announcing it,
  so a listener could be told a run had finished and then read a file still
  saying it was running. The write now happens first.
- Two more tests, 42 in total.

## 1.6.0

- **Right panel gains tabs**: Layer, Network, Needs — with collapsible sections,
  in the manner of a workflow editor's side rail.
- **Needs answers "what does this design require to run?"** and derives every
  answer from the graph rather than from a declaration, so it cannot go stale.
  It lists the plug-in blocks pulled in and which file each came from, runtime
  components, pretrained weights and whether they download, Python packages and
  why each is needed, which dataset kinds the Inputs can actually accept, the
  training loop this shape wants, and warnings — multi-input argument ordering,
  first-run downloads, and which layers will leave the Keras export incomplete.
- **Network** summarises the design: name, version, layer and connection counts,
  learnables, and every Input and Output with its shape and task.
- Selecting a layer brings the Layer tab forward, so clicking the canvas always
  goes somewhere useful.
- Four more tests, 40 in total.

## 1.5.0

The canvas reworked, taking the parts of a workflow editor that carry their
weight here.

- **Light canvas.** The dark blueprint suited a diagram; it fights a graph you
  read code off. Chrome stays dark, the board is white with a fine dot grid.
- **Nodes carry their code.** Each card now shows a type badge, a reference
  line, and the actual constructor it contributes to the generated file —
  `nn.Conv2d(3, 32, kernel_size=3, padding='same')` on the node itself, rather
  than only in the inspector.
- **Insert into a connection.** Hovering a wire reveals a `+` at its midpoint;
  clicking it opens a picker and drops the chosen layer into that connection,
  rewiring both sides and pushing everything below out of the way. Adding a
  normalization between an existing convolution and its activation is one click
  instead of drop-then-rewire.
- The picker offers only layers that can sit mid-chain — no Inputs, Outputs or
  runtime blocks.
- **Delete on the node.** A hover cross in the corner, rather than select-then-Delete.
- Merge nodes report how many inputs they are actually joining.
- Every layout calculation — fit, minimap, marquee, tidy, guided steps — now
  measures real card height rather than assuming one size.

## 1.4.1

- Fixed: the versioning test used Starlette's `TestClient`, which needs an HTTP
  client library the project does not otherwise depend on, so the suite failed
  in a plain virtual environment. It calls the route functions directly now.
  The suite is meant to run in a bare checkout and pulling in a dependency for
  a filesystem test defeated that.

## 1.4.0

- **Designs are versioned.** Save writes the next version instead of
  overwriting, and a selector beside the name opens any earlier one. A design
  you liked three edits ago is still there. Flat saves from before this are read
  as version 1 and left alone.
- **Navigation rail** down the left, replacing six tabs competing for width in
  the drawer. Design keeps the drawer collapsed so the canvas dominates;
  everything else opens it.
- **Warning count always visible** on the rail, green at zero, rather than only
  when the Problems tab is open.
- Delete removes a single version or the whole history.

## 1.3.0

A guided project catalogue: pick something to build, and it builds a layer at a
time with the reasoning attached.

- **Build tab** with **101 projects** across 15 categories — vision, medical
  imaging, tabular, sequences, language, generative, self-supervised, agents,
  detection, graphs, numerical, audio, anomaly detection, similarity,
  multi-input.
- Each step places one or more layers and says **why that layer**, **what you
  would use instead**, and what to watch for. The reasoning quotes real numbers:
  "this turns [64, 8, 8] into [4,096], which is why the next Linear is wide".
  That is why projects are generated from builders rather than written by hand.
- **Describe what you want** and the catalogue is searched for it. A keyword
  matcher, not a language model, and it says plainly when nothing fits rather
  than returning the least-bad answer as though it were right.
- Projects are a plug-in folder like blocks and recipes.
- Each project carries its data requirements, the recipe to use, settings worth
  starting from, what a working run looks like, and where it goes wrong. The
  pathology project leads with site-based splitting, because that is what
  actually ends those projects.
- Fixed, found by sweeping all 101: a detached branch step became the implicit
  parent of the next step, so graph networks wired the adjacency matrix in as
  node features and the linear solver received one input instead of two. A
  detached step no longer advances the chain, and an explicit connection to a
  step's first node now replaces the implicit one.
- Fixed: the request matcher scored a word by its rarest possible synonym rather
  than the tag it actually matched, so every medical project ranked as highly
  for "slides" as the slide-level project. It now weights by the matched tag's
  rarity, and "molecules" no longer stems to "molecul".
- Six more tests, 35 in total, including one that builds all 101 projects and
  checks each resolves and generates code.

## 1.2.1

- Fixed `release.sh`: it scraped the version with a regex for the first quoted
  string, which matched the docstring at the top of `version.py` rather than the
  number, and then tried to name a git tag after it. It imports the module now.
- The script also refuses anything that is not `N.N.N`, so a malformed version
  stops the release instead of reaching `git tag`.

## 1.2.0

The rest of the out-of-reach list, plus a release script.

- **GAN** recipe. Two networks, two optimizers, alternating updates, the
  non-saturating generator loss. The canvas graph is the generator; the
  discriminator is a second saved design picked in the form. This is the case
  that justified recipes owning their own backward pass. `Generator.json` and
  `Discriminator.json` ship as a working pair.
- **Reinforce** recipe. Policy gradients with a moving baseline and a CartPole
  environment built in, so it runs with no dependencies and no dataset. Solves
  the task: mean return climbs from 14 to the 300-step cap within four epochs.
- **Detection** recipe. Grid-based single-shot detection — objectness, box
  regression and class per cell, with centre-cell assignment. Draws its own
  squares and circles so the loss and the assignment can be exercised without
  annotated images; reaches recall 0.93 and class accuracy 0.95. Real
  annotations still need a loader.
- **`self_supplied` recipes** drive their own loop with no DataLoader at all,
  which is what reinforcement learning needs and nothing in a dataset can
  express.
- **`extra_models`** lets a recipe request further networks, built from saved
  designs.
- **`data_shape`** lets a recipe tell the loader what the data looks like when
  it differs from the model's Input — a GAN takes noise but reads images.
- **`release.sh`**: runs the tests, commits, tags from `version.py`, and pushes.
  It refuses to push if the tests fail.
- Fixed: a recipe metric named `loss` overwrote the objective in the epoch row,
  so REINFORCE reported its policy loss where the return should have been —
  including negative numbers for a quantity that cannot be negative. Non-objective
  metrics are now renamed on collision, and a test asserts the return stays
  positive.
- Six more tests, 29 in total.

## 1.1.0

Training loops become pluggable.

The five things listed as out of reach — GANs, diffusion, reinforcement
learning, contrastive pretraining, detection — were never architecture problems.
Every one of those networks already built on the canvas. What blocked them was
`train.py` assuming one model, one optimizer, and a loss computed from
predictions and labels. So rather than special-casing five workflows, the loop
itself is now a plug-in.

- **`recipes/` folder**, the same shape as `blocks/`: hot reload, isolated
  failures, editable in the app, scaffold from the New button.
- A recipe owns its **backward pass and optimizer steps**. Anything less general
  could not express a GAN, where two updates interleave and each needs its own
  graph handling.
- A recipe can **refuse a graph it cannot train**, with a specific message. The
  autoencoder says which shapes disagree; diffusion says exactly what to set the
  Input to.
- **Autoencoder** recipe — reconstruction and denoising. There is no label, which
  the old loop could not express at all.
- **Contrastive** recipe — SimCLR. Builds its own two augmented views per step
  and uses NT-Xent. Verified on structured images: within-class cosine
  similarity 1.000 against between-class -0.466, with no labels used.
- **Diffusion** recipe — DDPM training with a cosine schedule, timestep carried
  as an extra input channel, DDIM sampling for previews.
- Fixed during development: the first diffusion sampler used per-step DDPM
  coefficients while skipping steps, which under-denoises and diverges — samples
  came out in the range ±150 against data in [0, 1]. Replaced with DDIM, which
  is valid at any stride. The preview reports the sampled range against the data
  range so this class of failure is visible rather than silent.
- Six more tests, 23 in total.

## 1.0.1

- README rewritten as a repository landing page: what the tool is and is not,
  a quickstart above the fold, the worked example as the hook, and the reference
  material after it rather than before. No content dropped — the multi-input,
  core-layer and sampling sections are all still there, further down.

## 1.0.0

Packaged for release.

- **Test suite** in `tests/`, 17 checks, runnable with plain Python or pytest.
  The torch-dependent ones skip themselves when it is absent. They cover the
  things that would make the tool untrustworthy rather than merely broken: that
  generated code runs, that predicted shapes match what PyTorch produces, that
  the inspector shows the same text as the exported file, that the causal mask
  masks, and that resnet18 reimports to the exact parameter count.
- **Continuous integration** on Python 3.10 and 3.12.
- MIT licence, `.gitignore`, and directory placeholders. Weights, uploads and
  downloaded datasets stay out of version control; the worked example and its
  corpus ship.
- Fixed, and found by the new tests: `padding="same"` was accepted alongside a
  stride above 1. Keras allows that, PyTorch does not, so the canvas was
  approving a network the generated code could not build. It is now refused
  with the explicit padding to use instead.

## 0.9.0

Making large graphs navigable. Importing DenseNet121 produced 429 layers laid
out as a single strip 46,000 pixels tall — technically correct and impossible to
work with.

- **Deep graphs wrap into columns.** Past about seventy layers the layout folds
  into columns instead of running straight down. DenseNet121 now lands on a
  canvas of 4138 x 3610 rather than 258 x 46350.
- **Minimap**, bottom right, with the current viewport drawn on it. Click or
  drag to move around. Toggleable.
- **Find a layer** with Cmd/Ctrl+K. Type part of a name or type, arrow through
  the matches, Enter to centre on it and select it.
- **Marquee selection** — shift-drag on empty canvas to sweep up everything in
  the box.
- **Right-angled wire routing** as an option. Curves read better on small
  graphs, right angles on large ones.
- **Snap to a 20px grid**, off by default.
- Shape callouts on wires hide past sixty layers, where they turn into noise.
- Tidy uses the same column wrapping, so an already-open deep graph can be made
  navigable without reimporting.

## 0.8.0

- **Chat tab.** Type a prompt, get an answer from a model you trained. Pick the
  checkpoint, set temperature, top-k and length, and choose whether your text is
  wrapped in the corpus's turn format or continued as-is.
- The checkpoint is rebuilt from the design stored inside it and kept in memory
  after the first message, so replies come back in a fraction of a second.
- Vocabularies now travel inside the checkpoint, so a trained text model is
  self-contained. Older checkpoints fall back to the `.vocab.json` their
  TextGenerator node points at.
- Stop sequences: a dialogue reply ends at the end of its turn instead of
  running on into an invented next question.
- Characters outside the model's vocabulary are reported rather than silently
  dropped.

## 0.7.0

A worked example: a small GPT, built on the canvas and trained in the app.

- **`GPTStack` block** — pre-norm causal transformer blocks. The mask is the
  point: without it a position can read the token it is being asked to predict,
  and the loss collapses while the model learns nothing.
- **`TextGenerator` runtime block** — sampling with temperature and top-k.
  Runtime, not a layer, because generation is a loop that calls the model
  repeatedly.
- **Text corpora as a dataset.** Upload a `.txt`, and it becomes character-level
  next-token pairs. The vocabulary is written alongside it for the generator.
- **`language_modeling` task** on the Output layer: cross entropy over every
  position at once, reported with perplexity and next-character accuracy.
- **Samples during training.** A continuation is drawn after every epoch, so
  progress is legible as text rather than only as a falling number.
- Guard: a corpus vocabulary that disagrees with the Embedding or the final
  Linear is reported before the run wastes your time.
- Ships `saved/MiniGPT.json` and an original 471 KB corpus. Open the design,
  pick the corpus, train.

## 0.6.0

- **Import an existing model.** The Import button takes a torchvision
  architecture by name, an `.onnx` export, or a `.pt` holding a module, and
  rebuilds it as editable layers on the canvas.
- PyTorch import goes through `torch.fx`, so a traced `Conv2d` arrives carrying
  its real arguments rather than as an opaque box. Eleven of sixteen torchvision
  architectures rebuild with parameter counts identical to the originals,
  including all the ResNets, VGGs, MobileNets, DenseNet and RegNet.
- Models whose `forward` branches on tensor values cannot be traced into one
  graph, and the error says so rather than failing obscurely. A `.pt` holding
  only a state_dict is rejected with an explanation: weights carry no
  architecture.
- Operations with no equivalent in the registry become stub nodes that keep the
  original call in their values and are listed in the import summary. A stub
  that is flagged beats a substitution that looks right and is not.
- **Add and Multiply now broadcast**, following PyTorch's rules: axes must match
  or be 1. This is what squeeze-excite and every gating block need, and its
  absence was blocking MobileNetV3 and EfficientNet from importing.
- Fixed: layers named from `Sequential` submodules ("0", "1") generated invalid
  Python identifiers.
- Fixed: braces inside a Custom block's code were evaluated as template
  expressions; `{{` and `}}` are now literal braces.

## 0.5.0

Closing the gap with MATLAB Deep Network Designer.

- **Trained weights persist.** Every run saves its best epoch and its final
  epoch to `checkpoints/`, with the design embedded. Download them, reopen the
  design that produced them, or start a new run from them.
- **Transfer learning.** A new `Backbone` block wraps nine pretrained
  torchvision networks with their classifiers stripped: resnet18/34/50/101,
  vgg16, densenet121, mobilenet_v3_large, efficientnet_b0, convnext_tiny.
  Freezing is expressed as trailing stages left trainable, and a non-RGB input
  re-purposes the pretrained stem by averaging its kernels.
- **Start from checkpoint.** Matching tensors are copied and a resized head is
  reported and left fresh, so swapping the class count is a normal operation
  rather than an error.
- **Folder of images.** Point at a directory of class-named subfolders. Scan
  reports the classes and counts, and warns when the class count disagrees with
  your last Linear layer. Six augmentations, applied to training only.
- **Early stopping** after a configurable number of epochs without improvement.
- **Undo and redo** over the whole editing history, with buttons and
  Cmd/Ctrl+Z. Typing in a field collapses into one entry rather than one per
  keystroke.
- **Multi-select and clipboard.** Shift-click to extend, Cmd/Ctrl+A for all,
  drag to move a group, copy and paste with connections between the copied
  layers preserved and rewired to the new ids.
- Parameter totals that include a pretrained backbone are marked with a tilde,
  since that figure is a published lookup rather than derived from the graph.

## 0.4.0

- Selecting a layer now shows the code it generates. The inspector displays the
  constructor and the forward line for that node, verbatim from the generated
  file rather than reconstructed, so the panel cannot drift from the export.
- Block layers get an Edit button that opens their file in the Blocks tab. Core
  layers get Show in Code, which jumps to the generated file and highlights the
  line.
- Layers that ship a class definition (every block) can expand it inline.
- The inspector states where each layer is defined, and flags the ones with no
  Keras equivalent.

## 0.3.0

- Plug-in block system. Files in `blocks/` install layers into the palette with
  no restart and no edits to the core. A block that fails to import reports its
  traceback and is the only thing that breaks.
- Block editor in the Blocks tab: browse files, edit source, save with
  Cmd/Ctrl+S, hot-reload. New scaffolds a working skeleton.
- Two block kinds. `layer` is differentiable and lives in `forward()`.
  `runtime` wraps the trained model and generates a separate
  `build_runtime()` — search and self-play are not tensor transforms.
- Ten blocks shipped: ResidualBlock, SqueezeExcite, InceptionBlock, PolicyHead,
  ValueHead, MCTSSearch, GraphConv, RidgeSolve, ODEBlock, FixedPoint.
- Blocks can declare `learnables`, so the parameter count in the header stays
  exact when a graph uses them.
- Keras files now open with a header naming any node that has no Keras form,
  instead of silently emitting a different model.
- Fixed: `index.html` was resolved as `HERE.parent / "frontend"`, which broke
  when `main.py` sits at the project root. Four locations are now checked, and
  a missing page reports where it looked rather than raising a 500.

## 0.2.0

- Multi-input graphs train. Any number of Input layers is supported.
- Fixed: `forward()` takes its arguments in topological order, but inputs were
  collected in canvas order, so a two-tower graph could feed the wrong tensor
  into the wrong tower.
- Multiple Outputs train together; the first carries full weight, later heads
  are scaled by a configurable auxiliary weight.
- CSV upload with per-Input column mapping, text-column encoding, mean fill,
  and standardization from training-split statistics only.
- A class-count mismatch between the target and the last layer is reported in
  the training log.

## 0.1.0

- Drag-and-drop canvas with live shape propagation and per-node error messages.
- 34 core layer types.
- PyTorch and Keras generation from one graph.
- Training console with SSE metrics streaming.
- Wire thickness scaled by the log of activation volume.
