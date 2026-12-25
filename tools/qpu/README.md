# Quantum processing units in PaRSEC

The `device/qpu` component makes a quantum processing unit a device of the
runtime, next to the CPU and the GPUs. A task whose body is of type QPU
submits a quantum circuit and gives its worker back at once; the task is
completed, and its successors released, when the job has ended. Its inputs
(the circuit, its parameter values) and its output (the measurement counts)
are ordinary flows, so quantum tasks sit in the same task graph as classical
ones, across ranks.

There are two backends, and a third in a build that asks for it. The **mock**
runs in the process, samples the circuits exactly, and models a provider's
slots, queue and job times. The **adapter** backend is the client of a
separate program that runs the jobs; the two adapters that exist,
`parsec_qpu_adapter_qiskit.py` and `parsec_qpu_adapter_cudaq.py` in this
directory, run them on simulators, Qiskit Aer and CUDA-Q's. The **qrmi**
backend, built only with `-DPARSEC_QPU_WITH_QRMI=ON`, sends jobs to IBM's
Sampler through QRMI; it is the one backend in this tree that could reach a
quantum device, and it opens only with `device_qpu_allow_hardware`. No test
and no default setting can reach a quantum device.

The design, the implementation log of each milestone and the evaluation are in
[`docs/design/parsec-qpu-qaoa-plan.md`](../../docs/design/parsec-qpu-qaoa-plan.md).
The API is documented in
[`parsec/mca/device/qpu/device_qpu.h`](../../parsec/mca/device/qpu/device_qpu.h).

## Building

```bash
cmake -DPARSEC_DEVICE_WITH_QPU=ON ...
```

Off by default. It needs no provider SDK and no Python: the adapter backend is
plain C over a socket, and the adapter program is neither built nor installed
with PaRSEC. With the component off, a task class that has a QPU body and a
CPU body still builds; its QPU body is left out. The qrmi backend is a second
option, off by default, with its own dependencies: see "The qrmi backend".

## Writing a quantum task

In a JDF:

```
QEXEC(k)
k = 0 .. N-1
: Q(0)                                   /* a rank that owns a QPU */

READ  C   <- C PREP(k)                   /* a parsec_qpu_circuit_t */
READ  TH  <- TH PREP(k)                  /* its parameter values */
WRITE RES <- NEW  [type = RESULT]        /* a parsec_qpu_result_t and its entries */
          -> RES USE(k)

BODY [type=QPU]
{
    return PARSEC_QPU_SUBMIT_KEYED(C, TH, RES, 1024, my_key(k));
}
END
```

With DTD: a task class with a chore of type `PARSEC_DEV_QPU` whose body
returns `parsec_qpu_submit_dtd(es, this_task, circuit_index, params_index,
result_index, shots, key)`.

What the body must and must not do:

- Submit as the last thing it does, and return what the submission returns.
  It must not touch the task after that: the task may already be completed.
- Place the task on a rank that owns a QPU (`device_qpu_owner_rank`, or the
  ranks named in `device_qpu_devices`); a quantum task on a rank that owns
  none is refused.
- The circuit format is in `device_qpu.h` (`parsec_qpu_circuit_init`,
  `parsec_qpu_circuit_add`, `parsec_qpu_circuit_measure_all`). A circuit
  flagged `PARSEC_QPU_CIRCUIT_EMPTY` completes without a job.
- The key names the evaluation. The mock draws its samples from it, so the
  same key, circuit and parameters give the same counts in any order, at any
  attempt, alone or sharing a job with others; a sequential program that
  calls the sampler with the same key gets them too.
- A job that fails is retried (`device_qpu_max_retries`). A task whose jobs
  all failed still completes; the `status` of its result says what happened,
  and its successors decide what that means.

A task class may also have a CPU body: it runs in a context without a QPU
device.

## Several QPUs

A run has one QPU by default. `device_qpu_devices` lists several:

```bash
--mca device_qpu_enabled 1 \
--mca device_qpu_devices "mock@0 slots=4; mock@0 slots=2 delay=exp:20000; mock@3"
```

- **The list.** Entries are separated by `;` or `|`. Each is a backend, an
  optional `@rank` (`-1` is the last rank; without it, `device_qpu_owner_rank`),
  and `key=value` pairs. The position of an entry is the number of its QPU, so
  the list has to be the same on every rank. Without a list there are
  `device_qpu_enabled` QPUs, all alike.
- **Keys.** The limits of that QPU: `max_outstanding`, `max_batch`,
  `submit_interval`, `job_timeout`, `max_retries`, `unavailable_timeout`. They
  default to the parameters of those names. `job` and `first`, which default
  to `device_qpu_bind_<key>`. For the mock: `slots`, `delay`,
  `queue_delay`, `job_delay`, `first_delay`, `submit_delay`, `max_circuits`, `faults`,
  `threads`, `max_qubits`, `keep_circuits`, which default to `device_qpu_mock_<key>`. For the
  adapter: `address`, `timeout`, which default to `device_qpu_adapter_<key>`.
  A key the backend of the entry does not know is an error, and a list that
  cannot be read gives no QPU at all.
- **Which QPU runs a task.** The QPUs of a rank share the tasks that wait on
  that rank. A task is given to a QPU when that QPU has a place for its job,
  not before: no place stays free while a task that could use it waits, and a
  faster QPU runs more tasks. A QPU takes only circuits its backend can run.
  The result says which QPU ran the job (`qpu`).
- **Another rule: `device_qpu_bind finish`.** A simulator compiles a circuit
  at its first job, and that job takes longer; and QPUs are not all as fast.
  With `finish`, a task waits for a QPU that suits it better, for a time that
  is bounded by what it stands to gain.

  What a task costs on a QPU is a job there, what waits ahead of it there,
  and what a first job adds when that QPU has not run its circuit. What
  waits ahead: with more than one place, the jobs the backend holds beyond
  those it runs at once (seen from the times the backend reports, once a
  job was seen to wait there), each for its share of a job; and the time
  before the QPU may submit again (`submit_interval`, or the next asking of
  a submission that was not taken). Then:
  - A QPU on which the task costs no more than on any other QPU of the rank
    that could run it takes it at once, as with the default.
  - A QPU on which it costs more takes it once the task has waited for as
    long as it costs more there. So a task waits for the QPU that has its
    circuit for what a first job adds, and for a faster QPU for what a job
    takes longer on the slower one. A task that waits that long for the
    better way, and then takes the other, is done at most twice as late as
    was possible.
  - Of the tasks a QPU may take, it takes the first by priority and then by
    when it came, where a task that costs more on it counts as if it had
    come that much later. So its own circuits and new ones go first, but a
    task that waits for it is not overtaken there by tasks that came more
    than that much after it.
  - A QPU that has stood idle beside tasks it left, for as long as the first
    job of one of them costs, takes that one, once it has waited for what it
    costs more beyond the first job. No task is done sooner for it;
    but a QPU that leaves every task does none of the work. That idle time
    is counted only while some task waits, adds up over the run, and is
    spent once. It is spent only while every other QPU that has the
    circuit, or is compiling it, and on which the task costs less, is
    expected to be busy for at least as long as that first job (that time
    weighted as first jobs are, `bind_first_weight`): each QPU says when it
    expects to have a place free again, from when its backend took each
    job it runs (or the job it is about to give it), what a job and a first
    job take it, and the jobs its backend holds ahead of a new one. With one of them about to be free, a first
    job here would cost far more QPU time than the task gains, and the idle
    time is held back; the QPU looks again when that one is expected to be
    free, or, one that is free already or late, a job there later. Idle
    time held back that way pays all the same once it is six first jobs,
    and is then spent whole: a holder that is never far from free can still
    be one that is never short of tasks, and a QPU beside it takes its
    share.
  - A QPU on which every job of a task costs more (slower jobs, jobs ahead
    of it, an interval) and that has stood idle beside tasks for twenty
    times that, and for its first job, takes one, to measure again. A QPU
    that was slow for a while is left alone for that long before it is
    measured again.
  - A circuit that keeps running on a slower QPU costs its later jobs the
    difference each time. Seen from a faster QPU, the slower one is charged
    for that as well: a circuit that had k jobs there is taken to have as
    many again. So a faster QPU with a free place takes over a circuit once
    it has cost the slower one about as much as a first job; while the
    faster QPUs have no place, the slower one goes on with it.

  So a place can stay free while a task waits, on purpose, and a task can
  wait in a backend that runs fewer jobs than it holds while another QPU
  has a free place: for no longer than these times, as long as the
  estimates are right. How many jobs a backend runs at once is learned
  from the times it reports, once a job waited there beyond what the
  backend takes to start any job; it is what was seen, and never goes
  down.

  What a QPU needs is measured as its jobs end, from what its backend says
  of when a job started and ended, per task. A job: a moving average, and
  how far the jobs are from it; a QPU counts as slower than another only
  when its jobs take more than twice as long once that variation is taken
  off, and the others are taken to be equally fast. A first job: the
  shortest of the last eight jobs that carried a new circuit, less their
  tasks at the shortest of the last eight others, per circuit that was new;
  less than half the variation counts as nothing. A QPU that has timed
  first jobs only, fewer than four, is taken to be as fast as the others,
  and what it timed to be what its first jobs add; one that has timed four
  or more and nothing else, what a first job adds elsewhere less. `job=` and `first=` in an
  entry, in microseconds, say both for the time before: `first=` until the
  QPU has timed a first job, `job=` as one job among those it times. While
  nothing is known of any QPU, the rule is the default one. A circuit whose
  first job on a QPU failed does not count as run there. A circuit is known
  by its bytes: two tasks have the same one when every operation and every
  number in it is the same. A QPU remembers `circuits_kept` circuits (4096),
  the oldest forgotten first; with more circuits in use than that, every job
  is a first job to its table and the rule is close to the default (a
  backend that says which jobs were first jobs keeps what a first job adds
  right, but not where tasks go).

  Tasks that name their QPU go to it as with the default. One look weighs
  the task the default would give the QPU and the first 64 tasks of the heap
  they wait in, so with more tasks waiting than that the rule comes closer
  to the default. What it costs: a look that goes past the first task takes
  about 12 microseconds in a Release build, under the lock of the pool. The
  default, `free`, is the rule above.

  Where it loses, measured on the mock: a QPU that returns from an outage to
  circuits that are all on the others takes its share only for the time it
  stands idle, and only once that is six first jobs while the others are
  never far from free (in the test `bind:back`, 168 of 600 jobs and 1.0 s,
  where paying for one first job of idle time at a time gave 245 and
  0.87 s; beside a QPU whose first jobs take 100 ms, `bind:first:long`,
  1.87 s where it was 1.61); and in a run long enough, a QPU beside QPUs
  that are about to be free still moves a task each time its idle time
  held back reaches six first jobs, a first job paid a few milliseconds
  before one of them would have taken the task (one per first job of idle
  time before); with a QPU that is just under
  twice as slow, a circuit stays where it is (up to 35%); a task waits for a
  busy faster QPU every time, within the bound (up to 39% with five QPUs 2.5
  times slower than one); a QPU that was slow for a while is left alone for
  twenty times its excess (40% with eight slow jobs in a run of 2,000); one
  slow first job is taken for what first jobs cost there (3 to 6%); tasks
  told that a first job takes 100 ms wait 100 ms where a second place was
  free; a task waits for the QPU that compiles its circuit while that QPU's
  only place holds the first job, for as long as a first job takes (68%
  with first jobs as long as a submission interval of 500 ms).

  Where job times hardly vary, as on GPU simulators, two settings help a
  first run: `bind_first_weight 2`, with `bind_first` set to what a first
  job adds. A task then waits twice what a first job adds before it moves,
  and the first runs know that from the start. Measured before the idle
  time was held back as above, on eight GPU-simulated QPUs
  (CUDA-Q, 24 and 28 qubits) they made first runs within 3% of naming a
  QPU per block on 2 and 4 QPUs, where the rule alone was up to 36% slower,
  and reruns at 28 qubits on 8 QPUs within 4% of `free`'s. They are not the
  default: with them each circuit stays on fewer QPUs, and on the mock with
  job times that vary (a coefficient of variation of 1) reruns took up to
  1.5 times as long as with `free`.

  What a backend holds from before counts too. At the start of the service,
  each QPU asks its backend which circuits it holds ready to run (an adapter
  keeps them across its clients, and says which: `held` below) and takes
  them as circuits it ran; and what a first job takes there beyond a job,
  when the backend says it, is what the QPU starts from, unless `first=` was
  given. So an application run again against adapters that are still up
  finds its circuits where they are. An adapter that was started again holds
  nothing: the QPU forgets what it had there and asks again (a job put
  together between the moment the client found the new adapter and the next
  turn of the QPU's thread uses the old table). A job counts as a first job
  when its results say so (`first`), where the backend says it; otherwise
  when its circuit was not in the QPU's table. What a first job costs is
  what the backend has seen: the CUDA-Q adapter compiles at the first run
  and says what that takes; the Qiskit adapter compiles when it is given a
  circuit, so its first jobs take no longer and what it says is about
  nothing (and a circuit that goes to another of its adapters costs a
  transpilation there that no rule here sees). The figure is the adapter's,
  over everything it ran, for every client. The mock does the same with
  `mock_keep_circuits`, for tests.
- **A third rule: `device_qpu_bind width`.** A state-vector simulator takes
  longer for a job whose register has another number of qubits than the job
  before it: CUDA-Q 0.17 on an A100 took 6 to 10 ms more for each such job,
  whatever the two widths, and now and then over a second (24, 26 and 28
  qubits). With `width`, a QPU whose last task had another width than the
  task `free` gives it takes instead the first task of its last width among
  the first 64 that wait, of the same priority and that it may run. No place
  stays free for it: with no such task it takes the one `free` gives, and a
  task passed over 16 times is taken next. The statistics of each QPU say how
  many of its tasks changed width, with every rule, and how many this rule
  took ahead of the default.
- **Naming a QPU.** `PARSEC_QPU_SUBMIT_ON(q, C, TH, RES, shots, key)` in a
  JDF, `parsec_qpu_submit_on()` and `parsec_qpu_submit_dtd_on()` elsewhere:
  the job runs on QPU `q` and on no other. The task has to be on the rank that
  owns it. `PARSEC_QPU_ANY` is what the calls without `_ON` pass.
- **QPUs on several ranks.** A QPU does not take tasks that wait on another
  rank. The application spreads its quantum tasks over the ranks that own a
  QPU, through their affinity: `parsec_qpu_count()` and `parsec_qpu_rank_of(q)`
  say what there is, on every rank.
- **When a QPU fails.** A job that failed is tried again on another QPU when
  one can run it. A QPU whose backend takes no job for `unavailable_timeout`
  is given up on: its tasks go to the others, a task that named it completes
  as unavailable, and it is tried again with one job after a while, then
  after twice as long. A job its backend has not taken by then is asked once
  more before it is given up, since its answer may have come since it was
  last asked. A QPU whose backend cannot be opened is left out, with
  a warning, and the others are used.
- **Nothing can reach a quantum device** through a list either: one entry
  whose backend drives hardware, without `device_qpu_allow_hardware`, and no
  QPU of the list is used. (A backend that says so only once it is opened is
  closed again and left out.)

`parsec_qpu_device_info(q, &info)` describes QPU `q` from any rank.

## The adapter backend, and Qiskit

`--mca device_qpu_backend adapter` makes a QPU the client of an **adapter**: a
program that runs beside the application, takes circuits as OpenQASM 3 and
gives counts back. The adapter holds everything that belongs to a provider or
its SDK, so PaRSEC needs none of it. `tools/qpu` has two: one on Qiskit, which
this section starts with, and one on CUDA-Q, further down. What is said of the
socket, of adapters that go away and of hardware holds for both.

```bash
# Once, in a Python environment of your own:
pip install qiskit qiskit-aer qiskit-qasm3-import

# Start the adapter, then the application, on the node of the rank that owns the QPU.
mkdir -m 700 -p /tmp/$USER-qpu            # a directory nobody else can write to
python3 tools/qpu/parsec_qpu_adapter_qiskit.py --socket /tmp/$USER-qpu/a.sock &
mpiexec -n 4 tests/apps/qaoa/testing_qaoa -c 0 -- --mca device_qpu_enabled 1 \
    --mca device_qpu_backend adapter --mca device_qpu_adapter_address /tmp/$USER-qpu/a.sock
kill %1
```

- **What the adapter runs the jobs on.** Qiskit Aer, on the machine it runs
  on, with no account and no network.
  - Without `--device`: an ideal simulator.
  - `--device generic:N[:line|ring|full]`: the circuits are transpiled to the
    gates and the connectivity of a device model of N qubits, and run with
    its noise (`--no-noise`: without). The model is Qiskit's
    `GenericBackendV2`, a made-up device, not an existing one.
- **Results are reproducible.** What an evaluation gives depends on `--seed`
  and on the key of the evaluation, as with the mock: not on the order of the
  jobs, on what shares a job, or on how often a job was tried. They are not
  the counts of the mock, which samples by its own means.
- **Several QPUs.** Each entry of `device_qpu_devices` names its adapter:
  `adapter address=/path/a.sock|adapter address=/path/b.sock`, beside mocks if
  wanted. Two QPUs may share one adapter; each has its own jobs there.
- **The address is a Unix-domain socket**, which only the user who started the
  adapter can open, and the client talks only to an adapter that runs as its
  own user. An adapter does not start on a path where another one listens. Put the socket in a directory nobody else can write to: the
  client connects again by itself to whatever listens at that path. The path
  has to be shorter than 108 bytes. The adapter runs on the node of the rank
  that owns the QPU.
- **When the adapter goes away.** The client connects again by itself. An
  adapter that is the same process still has the client's jobs. One that was
  started again does not: those jobs are reported as failed and the runtime
  submits them again (`device_qpu_max_retries`). Jobs of an adapter that stays
  away for `device_qpu_unavailable_timeout` are given up, and the adapter is
  told to drop them if it comes back.
- **When the application goes away.** A run that closes its QPUs takes its
  jobs with it. One that ends without doing so (it crashed) leaves them at
  the adapter, which drops them `--idle-drop` seconds (600 by default) after
  the last connection of that client closed.
- **A call to the adapter can take as long as `device_qpu_adapter_timeout`**
  when the adapter is there and does not answer; a QPU's thread, and the end
  of the run, wait that long for it at most.
- **Hardware.** An adapter says, when a client connects, whether it drives a
  quantum device. One that does is used only with
  `--mca device_qpu_allow_hardware 1`, and an adapter that changes its answer
  during a run is dropped. This adapter always says no.
- **What crosses the socket**: circuits, parameter values, shot counts, keys
  and tags, and counts on the way back. The client reads no variable of the
  environment and no file.

`ctest -R adapter` runs the client against an adapter written for the tests
(`tests/runtime/qpu/qpu_adapter_loopback`, in C, which answers from the
sampler). The tests with Qiskit Aer are registered only when a Python with the
three packages is found; `-DPARSEC_QPU_ADAPTER_PYTHON=/path/to/python` names
it.

### The adapter for CUDA-Q

`tools/qpu/parsec_qpu_adapter_cudaq.py` is an adapter for the same backend and
the same protocol, which runs the jobs on a simulator of CUDA-Q.

```bash
# Once, in a Python environment of your own:
pip install cudaq

# One adapter is one QPU. Here, two QPUs that are two GPUs of the node:
CUDA_VISIBLE_DEVICES=0 python3 tools/qpu/parsec_qpu_adapter_cudaq.py --socket /tmp/$USER-qpu/g0.sock --target nvidia &
CUDA_VISIBLE_DEVICES=1 python3 tools/qpu/parsec_qpu_adapter_cudaq.py --socket /tmp/$USER-qpu/g1.sock --target nvidia &
tests/apps/qaoa/testing_qaoa -c 0 -- --mca device_qpu_enabled 1 \
    --mca device_qpu_devices "adapter address=/tmp/$USER-qpu/g0.sock|adapter address=/tmp/$USER-qpu/g1.sock"
kill %1 %2
```

- **Simulators only.** `--target qpp-cpu`, the default, is CUDA-Q's simulator
  on the CPU. `--target nvidia` is its simulator on a GPU; CUDA-Q asks for a
  GPU of compute capability 7.5 or more. The program takes no other target,
  and says that it drives no quantum device. With the CPU simulator it hides
  the GPUs of the node from CUDA-Q, which would otherwise start on one.
- **Threads.** The CPU simulator computes with `--threads` threads; without
  the option, with `OMP_NUM_THREADS` of the environment, and with one thread
  when that is not set. CUDA-Q also keeps a thread per core for compiling
  circuits, which do nothing between two new circuits.
- **One adapter is one QPU of CUDA-Q, and runs one job at a time.** Several
  QPUs are several adapters, each with its socket and its entry in
  `device_qpu_devices`, and for the GPU simulator each with a GPU of its own.
  `--target nvidia --option mqpu --qpu K` takes QPU K of CUDA-Q's own
  platform of several QPUs, which has one for each GPU it sees.
- **A GPU for the adapter is a GPU PaRSEC does not use.** PaRSEC's CUDA device
  takes 95% of the memory of every GPU it is given (`device_cuda_memory_use`),
  so the simulator finds none there. Keep the adapters' GPUs out of the
  application's `CUDA_VISIBLE_DEVICES`, or out of its `device_cuda_mask`.
- **Results are reproducible**, by the same rule as with the Qiskit adapter:
  they depend on `--seed` and on the key of an evaluation. They are the counts
  of neither the mock nor Qiskit Aer.
- **The circuits are read by the adapter itself**, and only as the backend
  writes them (`parsec_qpu_qasm_write`): CUDA-Q reads no OpenQASM 3 that has
  parameters. Another text is refused.
- **The first job of a circuit pays for compiling it**: about 0.1 s for a
  circuit of a hundred operations and 2 s for one of two thousand, on top of
  the job. A circuit that is kept takes about a megabyte, and
  `--max-prepared` circuits are kept (256 by default); an older one is asked
  for again, and compiled again, when a job needs it.
- **An angle that is no finite number** (a coefficient times a parameter value
  that is too large) fails its job. CUDA-Q itself would end the process.

The tests with CUDA-Q are registered only when a Python with `cudaq` is found;
`-DPARSEC_QPU_CUDAQ_PYTHON=/path/to/python` names it. They use the CPU
simulator. The adapter's reader is checked with any `python3`, against the
texts the test of the component's writer keeps (`ctest -R cudaq:reader`).

The two programs share `parsec_qpu_adapter_protocol.py`, which is the
protocol's side of an adapter and has to stay beside them.

### Circuits as OpenQASM 3

`parsec/mca/device/qpu/device_qpu_qasm.h` writes a circuit as OpenQASM 3 and
reads one back, without any dependency.

```c
int64_t n = parsec_qpu_qasm_write(circuit, text, room);          /* length of the text */
int rc = parsec_qpu_qasm_read(text, length, circuit, room, &info);
int slot = parsec_qpu_qasm_param_slot(text, length, "gamma");
```

- **The reader takes what `qiskit.qasm3.dumps` writes** for a circuit of the
  twelve gates of the circuit format and measurements: build the circuit in
  Qiskit, write it to a file, and read it into the flow of a quantum task.
  The k-th `input` of the text is parameter slot k (Qiskit writes its
  parameters in the order of their names).
- **What it refuses**, with the line and the reason: any other gate, an angle
  that is not a number times one parameter, a qubit measured into another
  bit, more than one register of qubits or of bits, physical qubits, and
  everything of OpenQASM 3 that is not a gate or a measurement.
- **rxx, ryy and rzz** are not in OpenQASM 3's standard library. The writer
  defines the ones a circuit uses. The reader skips gate definitions and takes
  the three names for what they say.

### The protocol

One line of JSON per message, over a stream socket; every request but `wake`
has a number, `seq`, and gets one answer with the same number and `"ok"`. A
64-bit value is a string, `"0x..."`. This is version 1.

| Request | Fields | Answer |
|---|---|---|
| `hello` | `protocol`, `session`: a name the client makes up, under which the adapter keeps its jobs | `protocol`, `backend`, `qubits`, `max_shots`, `max_jobs`, `max_circuits`, `physical`, `resumed`: the adapter knew the session |
| `prepare` | `circuit`: a name the client derives from the circuit; `qasm` | none. The adapter transpiles once and keeps the result |
| `submit` | `tag`; `entries`: for each circuit of the job `circuit`, `params`, `shots`, `key`, `attempt` | `job`. Asked again with a tag it has, the adapter answers with that job |
| `wait` | `timeout_ms`, `max` | `jobs`: those that ended and were not told yet, each `job` and `state` (`done`, `failed`, `cancelled`). Answered when there is one, when the time is up, or at `wake` |
| `wake` | none, and no `seq` | none of its own: the `wait` that is held is answered |
| `results` | `job` | `entries`: for each circuit `counts`, a list of `[bitstring, count]`; `since_start_ns`, `since_end_ns`, how long ago the job began to run (not when it was submitted) and ended; and `first`, whether no job with that circuit had run in this adapter when this one came to it (two jobs that overlap can both be first; only the first entry of a circuit in a job can be). The adapter forgets the job |
| `held` | `max` | `circuits`: the names of up to `max` circuits that ran in this adapter and are ready to run again, the most recently used first, whoever ran them; and `first_ns`, once a first job ended there, what a first job took beyond a later one of the same circuit (the protocol half of the adapter programs: the shortest of the last eight it saw; the adapter of the tests: its `-f`) |
| `cancel` | `job` | none. The adapter forgets the job, in any state |
| `abandon` | `tag` | `found`, and `job` when there was one under that tag, which is cancelled |
| `bye` | none | none. The adapter drops the session and what it holds |

A refusal is `"ok": false` with `error` and `why`. Three errors mean something
to the client: `busy` (ask again later), `unknown_circuit` (prepare it again)
and `unknown_job`; any other refuses the request for good. `held` and `first`
came later than the rest, in the same version: an adapter that refuses
`held` is taken to hold nothing, and results without `first` say nothing of
first jobs.

## The qrmi backend: IBM's Sampler through QRMI

With `-DPARSEC_QPU_WITH_QRMI=ON`, a QPU can send its jobs to IBM's Sampler
itself, in C, through QRMI (the Quantum Resource Management Interface), and
compile its circuits with Qiskit's C library. **No provider has taken a job
from it yet**: what it writes for the service is checked against Qiskit's own
writer and Aer, and what it reads back against results Aer's Sampler gave,
written as IBM's service writes them, and against a fake service in the
tests; see the end of this section for what that leaves unknown.

```bash
cmake -DPARSEC_DEVICE_WITH_QPU=ON -DPARSEC_QPU_WITH_QRMI=ON \
      -DQISKIT_C_ROOT=<qiskit sources>/dist/c -DQRMI_ROOT=<QRMI install prefix> \
      -DQISKIT_C_PYTHON_LIBRARY=<the libpython Qiskit's C library was built against> ...
```

- **What it needs.** Qiskit's C library 2.6 (built from Qiskit's sources with
  `make c`), QRMI's C library and header (checked with QRMI 0.28.1), and zlib.
  Qiskit's library needs the libpython it was built against, to link and to
  run, and starts no interpreter. The configure stops when one of them is
  missing, or when that libpython does not go with the library. With the
  option off nothing of it is searched for, and the build is as before.
- **It drives a device**, so it opens only with `device_qpu_allow_hardware 1`:
  without it the QPU is not used, and a warning says why. No test may name it
  (`runtime/qpu/no_hardware_in_tests`); the tests run the same code as
  `qrmi_test`, on a fake service inside the test program. Every test sets
  `device_qpu_allow_hardware` to 0 in its own environment, so that a shell
  or a file of MCA parameters that allows hardware does not reach the tests
  (`runtime/qpu/hardware_guard:environment`).
- **Credentials.** The backend reads none. QRMI reads its settings from the
  environment of the process: for a resource `R` of IBM's Quantum Compute
  Service, `R_QRMI_IBM_QCS_ENDPOINT`, `R_QRMI_IBM_QCS_IAM_ENDPOINT`,
  `R_QRMI_IBM_QCS_IAM_APIKEY` and `R_QRMI_IBM_QCS_SERVICE_CRN` (read in QRMI's
  sources, 0.28.1). Keep them out of scripts and logs. The backend never
  logs QRMI's error messages, since nothing says what they may hold; the
  kind of an error is. QRMI writes log records of its own to standard error
  (`RUST_LOG`, `warn` by default): keep it at `warn` or above, and use a
  release build of QRMI, since a debug build logs its connections at
  `trace`.

A QPU of the qrmi backend is one QRMI resource, named in `device_qpu_devices`
with the keys below, besides those every QPU takes (`max_outstanding`,
`max_batch`, `job_timeout`, ...):

```bash
--mca device_qpu_allow_hardware 1 --mca device_qpu_devices "qrmi resource=<name> max_circuits=8"
```

| Key | Default | What it does |
|---|---|---|
| `resource` | | The QRMI resource the jobs go to; required |
| `type` | `ibm-quantum-compute-service` | QRMI's type of that resource |
| `target` | | A file with the device's `{"configuration": ..., "properties": ...}` in JSON, read instead of asking QRMI for it (its path without spaces: the list is split at them) |
| `optimization` | 2 | Level of Qiskit's transpiler, 0 to 3 |
| `seed` | 12345 | Seed of the transpiler |
| `max_circuits` | 1 | Circuits a Sampler job carries; with `max_batch`, the tasks a job may carry |
| `max_shots` | the target's | Most shots a task may ask for |
| `poll` | 500 | Milliseconds before the first question about a job's state; each next one comes twice as late |
| `poll_max` | 5000 | The longest wait between two questions |
| `call_timeout` | `device_qpu_qrmi_call_timeout` | Milliseconds the runtime waits for one call to QRMI before it takes it for unanswered (see "A call that does not return") |

- **How a circuit is sent.** It is lowered to a Qiskit circuit, every gate
  first, then a barrier on every qubit, then the measures (otherwise the
  transpiler moves measures into the middle of the circuit); transpiled once,
  on the QPU's progress thread, against the target, with its parameters left
  symbolic; written as OpenQASM 3 on physical qubits, with an `input
  float[64]` for each parameter the transpiler left; and kept by its digest
  for the life of the QPU. A job's tasks that share a circuit with parameters
  are one pub, with a set of values each; the result of a job that compiled
  a circuit says it was the first (`FIRST`).
- **The target** is read once, when the QPU opens: a later calibration is not
  followed. Qubits and gates the properties mark as not operational are left
  out; fractional gates are not used.
- **A start QRMI cannot confirm.** QRMI gives IBM's tasks no tag, and nothing
  finds a task again by one, so a start that fails is final for its job, and
  its tasks are retried as new jobs. When QRMI cannot say whether the task was
  created, one may run, and be paid for, that nobody reads: a warning says so
  once, and `device_qpu_verbose 3` each time. A start that has not returned by
  its deadline is kept under the job's tag (see below). A start whose credentials are
  refused created nothing: the QPU is taken as out of reach, the same job is
  asked again later, and the QPU is given up after
  `device_qpu_unavailable_timeout`, as for any provider out of reach.
- **Waiting.** QRMI tells nothing by itself: the backend asks. A job whose
  state or result cannot be read for `unavailable_timeout` fails, and is
  stopped at the provider; a question refused for another reason than the
  task being unknown (credentials that expired, say) counts as no answer.
  Only a task QRMI says it does not know fails at once. A job the provider
  cancels is not retried: its tasks complete as cancelled.
- **A call that does not return.** QRMI's HTTP client for
  `ibm-quantum-compute-service` sets no time limit on a call, and none can be
  set (read in QRMI's sources, 0.28.1, and reqwest's, 0.12.28: TCP keepalive
  ends a connection whose peer disappeared, in about a minute, and not one
  whose peer stays and does not answer). So no thread of the runtime makes a
  call on a QRMI handle (the one that opens the backend creates the handle):
  each QPU has a thread of its own that makes every call, one at a time, as
  QRMI requires of a handle, and the runtime waits for an answer for
  `call_timeout` (20 s by default). Then:
  - a question about a job's state or result is taken for no answer, and the
    time without one counts from the question: the job fails after
    `unavailable_timeout` of silence, as when QRMI answers with errors;
  - a start is kept under the job's tag, and the backend answers that the
    job is pending. The runtime asks again with the tag every `retry_backoff`
    (100 ms), without doubling, and the backend answers from what it kept,
    without a call: still pending; the job runs, once the start has returned
    with a task; the provider is out of reach, once it has returned with the
    credentials refused; the start failed, once it has returned refused or
    unknown. A pending job is no sign of a provider out of reach: the job
    that tells whether a QPU that was down is back waits for its start, and
    the QPU is up again when the start returns with a task. A job is given
    up when it has waited `unavailable_timeout` (it is asked once more
    first, as any job is, above); then the task is stopped when the start
    returns, but it may have run, and been paid for, and the job's tasks
    run elsewhere. So a start may take longer than `call_timeout`, but not
    longer than `unavailable_timeout`. A QPU whose starts do not come back
    is taken for down by the runtime's own rules;
  - stops are not waited for: they are sent when the thread is free;
  - the target, at open: the QPU does not open.

  While that thread is in a call past its deadline, the calls asked of it are
  not made, and fail at once. The end of the context waits at most two
  deadlines for the progress threads and one per QPU to close its backend
  (60 s with one QPU and the default). A call still unanswered then is left
  to the QPU's thread, with a warning: it stops a task its start created
  late, sends the stops it owes, frees the handle, and ends; if the process
  ends first, they are never sent. A provider whose questions take longer
  than `call_timeout`, but answer, has its jobs failed and retried as a
  silent one would: raise it for such a provider, and keep it under half of
  `unavailable_timeout` (a warning says when it is not).
- **Threads.** Qiskit's transpiler and QRMI's runtime each start a pool of
  threads as wide as the node unless told otherwise: `device_qpu_qrmi_threads`
  (2) sets `RAYON_NUM_THREADS` and `TOKIO_WORKER_THREADS` in `parsec_init`,
  before the runtime starts its threads, when the list of QPUs names a qrmi
  backend, unless the environment sets them already. Each library reads its
  variable once per process, so setting them in the environment before the
  program starts is what works whatever else the program runs.

**Not known until a provider takes a job**: that the service accepts the
input (the text on physical qubits, the barrier, the `float[64]` inputs, the
values by position); the body of a result as the service sends it (the
decoder reads what qiskit-ibm-runtime's encoder writes, as transcribed from
its sources); a real target's JSON and its units; the limits on pubs, shots
and the size of an input; and what a job costs.

## Parameters

All are MCA parameters (`--mca device_qpu_<name> <value>`, or
`PARSEC_MCA_device_qpu_<name>` in the environment).

| Parameter | Default | What it does |
|---|---|---|
| `enabled` | 0 | QPUs in the next context; with `devices`, it only has to be set |
| `devices` | | The QPUs, when they are not all alike: see "Several QPUs" |
| `backend` | `mock` | The backend of the QPUs that `devices` does not describe: `mock` or `adapter` (or `qrmi`, which needs a list for its `resource`) |
| `allow_hardware` | 0 | Let a backend that drives a quantum device open |
| `owner_rank` | 0 | The rank of the QPUs for which `devices` names none (-1: the last) |
| `max_outstanding` | 8 | Jobs at the backend of one QPU at once; the others wait, by task priority then arrival |
| `max_batch` | 1 | Tasks that may share one job: only when more tasks wait than jobs can be submitted, spread over the free places, never held back to fill one |
| `submit_interval` | 0 | Milliseconds between two submissions |
| `max_retries` | 2 | Jobs a task may have after its first |
| `job_timeout` | 0 | Milliseconds a job of one task may take (n times that for a job of n tasks); 0: no limit |
| `unavailable_timeout` | 60000 | Milliseconds a backend may take nothing before its QPU is given up on; the tasks that no other QPU can run complete as unavailable |
| `retry_backoff` | 100 | Milliseconds before a submission that was not taken is asked again (doubles, up to 30 s); a submission the backend says is pending is asked again at this interval, without doubling |
| `poll_max` | 1000 | Longest a progress thread sleeps (each QPU has one) |
| `bind` | `free` | Which waiting task a QPU with a free place takes: `free`, the first it may run; `finish`, a task that costs more on it than on another QPU (a first job of its circuit, slower jobs, jobs its backend holds ahead of it, a submission interval) waits for the other first, for as long as it costs more (see "Several QPUs") |
| `bind_first_weight` | 1 | With `finish`: how much of what a first job adds counts in the comparison (0: none of it) |
| `bind_job` | 0 | With `finish`: microseconds a job is taken to need on a QPU before it has timed one; it then counts as one job among those it times (0: nothing is assumed, and the QPU is taken to be as fast as the fastest that is known) |
| `bind_first` | 0 | With `finish`: microseconds the first job of a circuit is taken to add until a QPU has timed a first job (0: nothing is assumed, and it is taken to add what it adds on the other QPUs) |
| `circuits_kept` | 4096 | With `finish`: of how many circuits a QPU remembers that it ran them, the oldest forgotten first; with more circuits in use than this, every job is a first job and the rule is close to the default (0: none is kept) |
| `verbose` | -1 | Verbosity (negative: that of the devices) |

The mock:

| Parameter | Default | What it does |
|---|---|---|
| `mock_seed` | 1 | Seed of the samples and of everything else it draws |
| `mock_delay_seed` | 0 | Seed of the times alone (0: `mock_seed`): other job times, the same answers |
| `mock_slots` | 4 | Jobs it runs at once; the others queue inside it |
| `mock_delay` | `const:1000` | Time of one circuit: `const:<us>`, `uniform:<min>:<max>`, `exp:<mean>`, `lognormal:<median>:<sigma>`, `replay:<file of us>` |
| `mock_job_delay` | `const:0` | Time every job takes on top of its circuits |
| `mock_first_delay` | | Time a circuit adds to its job when this mock had not taken it before, as a simulator that compiles; not set: nothing |
| `mock_keep_circuits` | 0 | Keep the circuits a mock took for the next mock of the same QPU in this process, across starts of the service, as an adapter that outlives its client; with it, or with `mock_first_delay`, the mock says which circuits it holds and which jobs were the first of their circuit |
| `mock_queue_delay` | `const:0` | Time a job waits in its slot before it runs |
| `mock_submit_delay` | 0 | Microseconds it takes to answer a submission, as a provider's round trip does |
| `mock_max_circuits` | 64 | Circuits it takes in one job |
| `mock_faults` | `none` | Faults to inject: `<fault>:<rule>=<value>,...` with fault one of `fail hang unavailable lost reject noresult duplicate late cancelled`, rule one of `p first every key for` |
| `mock_threads` | 2 | Helper threads that sample the circuits |
| `mock_max_qubits` | 24 | Widest circuit it takes (at most 30; 2^(n+4) bytes per helper) |

The adapter backend:

| Parameter | Default | What it does |
|---|---|---|
| `adapter_address` | | Path of the Unix-domain socket the adapter listens on; a QPU of `devices` may name its own with `address=` |
| `adapter_timeout` | 60000 | Milliseconds the client waits for the answer to one request before it takes the adapter for out of reach and connects again (`timeout=` in `devices`) |

The qrmi backend:

| Parameter | Default | What it does |
|---|---|---|
| `qrmi_threads` | 2 | Threads of Qiskit's transpiler and of QRMI's runtime, each set in `parsec_init` when the list names a qrmi backend, unless the environment sets `RAYON_NUM_THREADS` or `TOKIO_WORKER_THREADS` |
| `qrmi_call_timeout` | 20000 | Milliseconds the runtime waits for one call to QRMI (a start, a question about a job, the target) before it takes it for unanswered; `call_timeout=` in `devices` |

`device_show_statistics 1` prints one line per QPU (tasks, jobs, failures,
retries, the most jobs outstanding, the jobs that carried several tasks, and
the mean time of a job) and one for the rank (the tasks in all, the most that
waited, and those given to another QPU). With `bind finish` a QPU has one line
more: the tasks it took by where their circuit was, and how many of those
whose circuit was elsewhere it took for the time it had stood idle; how many of
all of them it took before they had waited what they cost more there (for that
time, or to measure again); how often its idle time was held back, a QPU that
had the circuit being about to be free, and how often it paid all the same,
once it was six first jobs; the circuits that were new to it, how
often a look left the tasks to others for a while, and what it takes a job and
a first job to need; and, when its backend says so, the circuits it held, how often it lost
them, and how many entries of its jobs it said were first jobs.

## The application: block-decomposed QAOA

`tests/apps/qaoa/`. A weighted MaxCut graph is split into blocks; each round
updates every block in colour order, and each update runs a few SPSA steps of
two quantum evaluations each.

| Program | What it is |
|---|---|
| `testing_qaoa` | The application as one PTG taskpool (system C; D with `device_qpu_max_batch` above 1; C-sync with `-y`), compared byte for byte with the sequential reference |
| `qaoa_mpi` | The same algorithm as a hand-written MPI program (baseline B); takes the device parameters after `--` |
| `qaoa_reference` | The sequential reference; with `-b`, every job a blocking call through the mock (system A) |

Instances: `-i NAME` for a fixed one, or `-g [ring|grid|complete|rand:]K:N:C:X`
for K blocks of N vertices; N and C may be lists that the blocks take in turn,
`grid:16:20,28:10,14:2` for blocks of 20 and 28 vertices. `-M` prints one line a script can read, `-L PREFIX`
the timestamps of every job and update. With several QPUs the blocks' jobs go
to whichever QPU of their rank has a place; `-Q` makes every block name its
own QPU. With QPUs on several ranks, the blocks' quantum tasks go to those
ranks in turn.

A block keeps one circuit for the whole run: the fields its neighbours put on
its qubits are parameters of the circuit, one per layer and qubit of the
boundary, whose values each job carries beside gamma and beta. So a simulator
that compiles a circuit at its first job compiles each block's once per QPU,
however often the neighbours change. `-N` (all three programs) gives the
circuits of before, where a field is a number in the circuit and the circuit
changes with it. Each rotation is by the same double either way. With
PaRSEC's sampler (the mock, the loopback adapter) the counts, and so every
result, are the same: unless given `-c 0`, `testing_qaoa` runs the reference
both ways and compares them bit for bit. They were the same in the tests made
with Aer and with CUDA-Q on the CPU; a simulator that groups the gates
otherwise may differ in the last bits.

```bash
mpiexec -n 4 tests/apps/qaoa/testing_qaoa -g grid:16:10:4:2 -T 8 -R 4 -- \
    --mca device_qpu_enabled 1 --mca device_qpu_mock_delay lognormal:14142:0.8326 \
    --mca device_qpu_max_outstanding 16 --mca device_qpu_mock_slots 16
```

## Benchmarks

`tests/runtime/qpu/qpu_bench` runs chains of classical work and quantum jobs:
with the QPU device (system C), with an empty CPU body instead (what the QPU
path adds), with a CPU body that holds its worker for the time of a job
(C-block), or without the runtime (`-A`, system A).

The experiment scripts, the timing model and the raw results of the evaluation
are kept outside version control.
