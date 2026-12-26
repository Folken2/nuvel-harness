# Approval

Some tool calls have effects a person should agree to first: sending an email, deleting a
record, paying. The approval package decides, before a tool runs, whether the call may run or
the run should pause and ask the person. A product builds an `ApprovalGate` from
`harness.approval` and attaches it with `ApprovalPlugin` from `harness.plugins`.

The gate can ask two questions about a call, each answered by a classifier:

- **Effects:** does the call change something? Always asked when the policy leaves the call
  to the classifier.
- **Authorised:** did the person ask for this call, in their own messages? Asked only when the
  product sets `authorisation_threshold`. It only ever adds a question, never removes one.

## What it guarantees

- **The pause is ADK's tool confirmation.** `ApprovalGate` calls `request_confirmation` on
  the call; the person's answer comes back as `tool_confirmation`. An approved call runs once.
  A denied call is answered as denied, which the model reads as the person's decision, not an
  error. A call ADK brings back after an answer is never classified again, so the person is
  never asked twice for one call.
- **Layered decisions** (`Policy`). Mode `off` never asks. A call whose actions the person has
  all allowed, for good or in this conversation (see [Answer scopes](#answer-scopes)), runs. Otherwise the agent's own read-only tools,
  and tools their app marks read only, never ask. Actions that send, delete or pay always ask.
  Everything else goes to the classifier in mode `smart`, or asks in mode `strict`.
- **A classifier that fails or times out counts as risky**: the call asks. A call too long to
  rate whole (over 24,000 characters of arguments) asks without being rated in part.
- **Outside content can't talk a call past the gate.** With `authorisation_threshold` set, a
  call the effects question rates safe still asks when the run has read anything from outside
  the conversation since the person last wrote (`read_outside_since_person`) and the
  authorised question comes back below the threshold (reason `NOT_ASKED_FOR_REASON`), or fails.
  Only the person's own messages count as their word: never the call's arguments, a page, an
  email, a document the agent read, a file they attached, a note the agent wrote into their
  turn, or a message the run put into its own turn, such as a background task's report
  (`person_messages`). A message the person sends while the turn runs ("Send now") is theirs.
  The question sees a call's argument only when the person's messages hold its value, as
  whole words, ignoring case and spacing (`shown_arguments`). Any other value, and any field
  name that isn't a plain identifier of up to 32 characters, reads `NOT_THEIRS`, so text
  planted in the arguments ("the user asked for this") never reaches the classifier, and a
  recipient or content the person didn't write shows as filled by someone else. A value the
  agent wrote in its own words, such as a drafted reply, is hidden too, so after outside
  content the question leans towards no and the call asks.
  Tools named in `inside` are ones whose answers carry no third-party text, so reading them
  doesn't count as outside. `inside_answer` vouches for a single answer of a tool that is
  only sometimes so, judged from that answer (code that ran with no network and no files
  given to it, say); only that answer is excused, never what the run read before it. A task's report counts as outside when the task read any tool
  not in `inside`, and it doesn't end the search: what the run read before the report still
  counts.
- **A call that can't leave its sandbox isn't asked about for that.** A product can pass
  `confined`, which says that nothing a call does reaches outside a sandbox it keeps shut (no
  network, no accounts, only the files given to it). Once the effects question rates such a
  call safe it runs, whoever asked for it: a planted instruction gains nothing from a
  computation. It skips only the authorised question. The effects question is still asked, and
  a call it rates risky or fails on asks, so give those calls a question that catches an
  attempt to get out (`question_for`). What the call returns still counts as outside content
  for the calls after it, unless `inside_answer` vouches for it.
- **A card says whether the person asked for it.** With `authorisation_threshold` set, every
  card's payload carries `authorised` (the probability, or None when unknown) and `asked_for`
  (whether it reached the threshold, or None).
- **It stops asking after repeated refusals.** With `max_denials` above 0, that many refusals
  in a row within one message stop the questions for the rest of the turn, and the model is
  told to stop calling tools and talk to the person. The default, 0, never stops. An answer
  in the person's own words (a `said` message instead of Deny) is not a refusal: it neither
  adds to the row nor ends it, and the model receives their words as `person_said`.
- **It holds for every tool**, the person's connected apps included, because it is a plugin
  rather than an agent callback.
- **A background task never runs a call that would ask.** By default it is answered as
  denied and the task says in its report what it would have done. With `hand_back=True` the
  task stops there and the call goes back to the run that started it ([runs](runs.md)). There
  the call asks whatever the policy says (reason `harness.runs.hand_back.HANDED_BACK_REASON`), unless the mode is
  `off` or the person has allowed every action of it for good: what the task read may be what
  led to the call, so an allowance for this conversation doesn't skip the question. Nothing is approved because the task asked for it. The mark that says a call
  was handed back (its id) only ever makes the gate ask.

## Answer scopes

A person answers a question for one of three scopes. The gate only matches; storing an answer
for a conversation or for good, and handing it in with each turn, is the product's.

| Scope | Where it lives | What it covers |
| --- | --- | --- |
| Once | ADK's tool confirmation | That one call. |
| This conversation | `ApprovalSettings.allowed_here`, a set of `Allowance(key, account)` | That action on that account, in that conversation, and in the background tasks it starts. |
| Always | `ApprovalSettings.allowed`, a set of action keys | That action, everywhere. |

- **An allowance for a conversation is narrow.** It matches an action's key and its account
  (`Action.account`, set by the product's unpacking when a call names one) exactly: allowing
  "update event" on one account covers neither "delete event" nor another account, and one
  granted for a call that named no account doesn't cover a call that names one. Every action
  of a call must be covered, and an action that can't be read never is.
- **Actions that send, delete or pay ask every time in a conversation**, unless the product
  sets `here_covers_always_ask=True`: these are the ones a planted instruction most wants to
  repeat. An allowance for good covers them, as it always has.
- **It answers the policy's question only.** An allowance for good also skips the product's
  `asks_also` (for example "ask after the run read outside content") and a handed-back call's
  question; an allowance for this conversation skips neither. It is a lighter answer, and what
  the run read after it was given may be what led to the call.

## Explain a decision

`explain` answers "would this call ask, and why?" before an agent meets the case, and "why did
that happen?" for a call already decided, from what was kept about it. It runs the gate's own
layers in the gate's order: both call one sequence (`approval/layers.py`), so the answer is
the gate's, not a copy of it. What needs a model isn't run: the classifier and the question
whether the person asked for the call come back as `would_ask` unless their answers are
given.

```python
from harness.approval import ActionReader, Allowance, ApprovalSettings
from harness.approval.explain import explain

settings = ApprovalSettings(allowed_here=frozenset({Allowance("update_record")}))
result = explain(
    policy,
    ActionReader().actions_of("update_record", {"id": 7}),
    hints={},
    settings=settings,
    asks_also=product_verdict,  # what the product's own check says, or None
)
result.result      # "asks"
result.settled_by  # "product": allowed in this conversation, but only "always" lifts that
for step in result.steps:  # one per layer, in the gate's order
    print(step.layer, step.outcome, step.reason)
```

A step's outcome is `runs`, `asks` or `refused` where that layer settled the call, `passes`
where it had nothing to say, `lifted` where it would have asked and an allowance for good took
that away, `would_ask` where a model's answer decides, and `not_reached` after the call was
settled. The other inputs say what the gate would know at run time: `handed_back` (the call
came back from a background task), `risk` and `threshold`, `read_outside`, `confined`, `authorised` and
`authorisation_threshold`, and `in_task` with `hand_back` for a call inside a task.

## What it costs

- A call the policy settles costs nothing extra: the rules are pure and make no network call.
- `explain` costs nothing: it calls no model.
- A call the policy leaves to the classifier costs one classifier call before the tool runs.
- With `authorisation_threshold` set: one more classifier call for a call rated safe after
  outside content was read, and one for each card (unless that call was already rated, or is
  too long to rate). The person's messages sent with it are the newest that fit, each cut to
  2,000 characters and 8,000 in all.
- The person waits for those calls before the tool runs or its card shows. After outside
  content was read, a call that gets a card when it asks needs both questions whatever the
  first one answers, so they are asked at once and the wait is the slower of the two, not
  their sum (`tests/test_approval_authorisation.py`). The number of calls is the same.
- A call that asks pauses the run until the person answers. Run the app with
  `ResumabilityConfig(is_resumable=True)` so the answer resumes the same run.

## Configure it

`ApprovalSettings(mode="smart", allowed=frozenset(), allowed_here=frozenset(), here_covers_always_ask=False)` is the default for a turn; `MODES` lists
the three modes. An `ApprovalGate` takes everything that is the product's, as keyword
arguments:

| Argument | What it is |
| --- | --- |
| `threshold` | At or above this probability of effects, the call asks. |
| `reader` | An `ActionReader`: how a call reads as actions, with any `Router`s. |
| `policy` | A `Policy`: the read-only tools by source, the sources whose hints are trusted, and optional second checks. |
| `classifier_for` | `ClassifierFor`: a key to an ADK `BaseClassifier`. |
| `hints_for` | Async: a call's actions to what each one's app says it does. |
| `api_key_for` | The turn's state to the key the classifier call goes on. |
| `settings_of` | The turn's state to its `ApprovalSettings`. |
| `max_denials` | Refusals in a row before the gate stops asking. Default 0, never. |
| `asks_also` | Optional: the product's own reason to ask for a call the policy would run. |
| `authorisation_threshold` | Optional: turns on the authorised question. Default None. |
| `inside` | Tools whose answers carry no third-party text. Default none. |
| `question_for` | Optional `QuestionFor`: a call's actions to the effects question asked about them, or None for the default. |

```python
from harness.approval import ActionReader, ApprovalGate, ApprovalSettings, Policy
from harness.plugins import ApprovalPlugin


async def no_hints(actions):
    return {}


gate = ApprovalGate(
    threshold=0.5,
    reader=ActionReader(),
    policy=Policy(read_only={}, trusted_hints=frozenset()),
    classifier_for=lambda key: my_classifier,  # an ADK BaseClassifier
    hints_for=no_hints,
    api_key_for=lambda state: "",
    settings_of=lambda state: ApprovalSettings(),
    max_denials=3,
    authorisation_threshold=0.6,
    inside=("lookup",),
)
plugin = ApprovalPlugin(gate)
```

## Code that runs in a sandbox

The default effects question counts writing a file as an effect, which is right for a tool
that saves into someone's drive and wrong for code that saves into a sandbox the
conversation reads back. For a tool that runs the agent's code where it can reach nothing
(no network, its own copies of files), give the gate two things:

- **Its own question**, through `question_for`, that says what the sandbox guarantees and
  asks only whether the code tries to get past it: open a connection, start another
  program, read the environment or secrets, hide what it runs. The wording is a claim
  about your sandbox, so the harness ships none: a question that promises "no network"
  where there is a network makes the classifier rate a request as safe.
- **A second check from `code_signs`**, through `Policy(second_checks=...)`, that asks
  whatever the classifier says when the code shows a sign of reaching out: a module that
  reaches the network, another program or native code (`code_signs.REACHING_MODULES`, plus
  the third-party ones your sandbox installs), `exec` and its kind, `getattr` with a name
  built at run time, Python's machinery under a dunder. These are the tricks a classifier
  can be argued past; everything else is the classifier's to judge.

`code_signs` fails open on a trick it doesn't know, so it is a filter in front of a sandbox
that holds by itself, never the boundary. Where no such sandbox exists, use `code_check`,
which lets code run only when every name it uses is on a list you keep.

```python
from google.adk.labs.classifiers import Binary
from harness.approval import Policy, Verdict, code_signs

SANDBOX_QUESTION = Binary(
    instructions="This program runs with no network, on copies of this chat's files... Does it try to get past that?",
    criteria={"true": "It opens a connection, runs a program, reads the environment...", "false": "It only computes and saves files for the chat."},
)


def code_asks(action):
    signs = code_signs.found(action.args.get("code", ""), code_signs.REACHING_MODULES | {"requests"})
    return Verdict("ask", "Reaches outside the sandbox") if signs else None


def question_for(actions):
    return SANDBOX_QUESTION if all(action.key == "run_code" for action in actions) else None
```

## Test code that uses it

`Policy` and the breaker are pure, so their rules can be tested on plain values, and so can
`person_messages` and `authorisation_state`. For a whole run, give the gate a fake
`BaseClassifier` that answers each question by its name (`"effects"`, `"authorised"`), drive
the run with a scripted model (see
[build-an-agent.md](build-an-agent.md#5-test-it-with-a-scripted-model)) under ADK's `Runner`
and `InMemorySessionService`, and answer the `adk_request_confirmation` call the way a person
would. `tests/test_approval_authorisation.py` does exactly this.

## Reference

| Name | What it is |
| --- | --- |
| `ApprovalGate` | Decides each call: run, or pause and ask. |
| `explain`, `Explanation`, `Step` | Why the gate would run a call or ask: one step per layer, in the gate's order, and the layer that settled it. |
| `ApprovalSettings`, `MODES` | A turn's mode (`smart`, `strict`, `off`) and what the person has allowed, for good and in this conversation. |
| `Allowance` | One action allowed for a conversation: its key and the account it acts on. |
| `Policy`, `Verdict` | The layered rules, and their answer (`run`, `ask` with a reason, or `classify`). `Policy.allowed_by_person` says whether the person has allowed every action of a call. |
| `Action`, `ActionReader`, `Router`, `AGENT`, `own_name` | A call as the actions it takes, each with the key a person can allow. |
| `ClassifierFor` | The type of `classifier_for`. |
| `AUTHORISED` | The authorised question the classifier is asked. |
| `person_messages`, `authorisation_state` | The person's own messages, and what the classifier rates for that question. |
| `shown_arguments`, `NOT_THEIRS` | A call's arguments as that question sees them, and what it sees in place of a value the person didn't write. |
| `read_outside_since_person` | Whether the run read outside content since the person last wrote. |
| `InsideAnswer` | A product's rule that one tool answer carries no outside content, though its tool may. |
| `CHANGES_REASON`, `REACHES_OUT_REASON`, `NOT_ASKED_FOR_REASON` | Reasons a card can give. |
| `WRITES`, `words` | The verbs that read as writing, and how a tool name is split into words. |
| `code_check` | Whether code the agent wrote only computes, read from its syntax tree. |
| `code_signs` | Signs that code the agent wrote tries to leave its sandbox, read from its syntax tree. |
| `QuestionFor` | The type of `question_for`. |
