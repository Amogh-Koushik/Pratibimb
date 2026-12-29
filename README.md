# Pratibimb · प्रतिबिंब

**A personal attention twin for Android**

![Android 13+](assets/badges/android.svg)
![Kotlin](assets/badges/kotlin.svg)
![Python 3.12](assets/badges/python.svg)
![On-device inference](assets/badges/inference.svg)
![Prototype](assets/badges/status.svg)

CASCADE ’26 · TantraFiesta 2026 · IIIT Nagpur · Theme 3, Attention Economy · PS 3.3, The Attention Digital Twin

A notification takes a second to read. It can cost you the whole train of thought.

Pratibimb means *reflection* in Sanskrit and Hindi. During a focus session, it asks two questions about each notification. **How much focus could this interruption cost? How much would it matter if it waited?** It can deliver a message now or keep it in an encrypted tray for your next break.

## Pratibimb on Android

| Start focus | Held Tray | Active session |
| :---: | :---: | :---: |
| ![Choose a session length](assets/screenshots/session-start.png) | ![Review a held Instagram reel](assets/screenshots/session-tray.png) | ![Check the timer or take a break](assets/screenshots/session-active.png) |

Choose a session length on **Home**. If a notification can wait, Pratibimb keeps it in the **Held Tray**. Release it early, mark it as important, or review the digest at your next break.

[Try the app](#try-the-app) · [How it learns](#how-it-learns) · [Decision example](#a-decision-in-numbers) · [Evaluation](#evaluation) · [Developer setup](#developer-setup) · [Team](#team)

## Pull ≠ Worth

Imagine debugging a failing test. A shopping alert offers a discount that expires soon. A classmate sends a quiet reminder that the placement form closes in 20 minutes. You might open the sale first and still wish you had seen the reminder sooner.

| Signal | What it predicts | What teaches it |
| --- | --- | --- |
| **Pull** | Will you open it, and how long might you be away from your task? | Observed opens, non-opens and estimated time away |
| **Worth** | Would you want this interruption now? | Explicit importance feedback, starting from a hand-set estimate |

Opening a promotion quickly can raise its predicted Pull. **That tap alone can never raise its learned Worth.** This lets the twin learn which apps are hard to resist without treating them as priorities.

## Try the app

1. Open [app/](app/) in Android Studio, sync Gradle and run on an Android 13+ phone. For a sideloaded build, Android may require **App info → ⋮ → Allow restricted settings** before notification access is available.
2. Follow the permission checklist. Notification access lets Pratibimb see incoming alerts. Usage access helps estimate time away, and Do Not Disturb access supports focus sessions.
3. Choose **Student coder** or **Night-shift nurse** as a starting profile. Changing profiles keeps your learned history.
4. Start a focus session. Begin with **Observe** to see what the twin would have held. **Suggest** offers a recommendation. **Auto** can act on it.
5. Inspect the decision in Live Twin, review delayed items in the held tray and give importance feedback. At a break, the app can group released items into a digest.

The app runs with bundled parameters. You can try it without running Python, a server or an LLM.

### Where it helps

| Situation | What the app can do | Benefit |
| --- | --- | --- |
| Studying for exams | Group a busy chat into a tray entry while allowing a direct mention through | Follow the conversation at a break |
| Coding | Delay a promotion or a streak reminder and show its estimated interruption cost | Keep the current task in mind |
| Waiting for a login code | Pass through a recognized OTP from a configured trusted source | Finish signing in during a focus session |
| Working irregular hours | Start with a different profile and mark specific senders as always allowed | Tune the policy to your own routine |

These are examples of intended behaviour. Actual actions depend on the profile, permissions, detected signals, settings and history.

## How it learns

The cold-start problem is simple. On day one, the phone has never seen how *you* react to a group chat during a study session. Pratibimb begins with starter values and replaces their influence gradually as observations accumulate.

```mermaid
flowchart TD
    A[Notification and focus context] --> P[Pull]
    A --> W[Worth]
    P --> B[Beta-Binomial open estimate]
    P --> D[Log-normal duration]
    W --> L[Logistic prior and label counts]
    B --> M[400 shared Monte Carlo draws]
    D --> M
    L --> M
    M --> R[Compare show and delay costs]
    M --> C[Decision card with P10 to P90 ranges]
    R --> F[Overrides, policy and Android rules]
    F --> H[Deliver now]
    F --> I[Hold until break or time cap]
    classDef pull fill:#193d52,color:#fff,stroke:#66bceb
    classDef worth fill:#42305f,color:#fff,stroke:#bd99ef
    class P,B,D pull
    class W,L worth
```

### 1. Estimate the chance of opening

[Pull](engine/pull.py) uses **hierarchical partial pooling** with **Beta–Binomial-style** updates. It first estimates the phone-wide open rate, then the category rate, then the rate for a category in a particular state. Category and state multipliers adjust each starting estimate.

```text
updated rate = (prior weight × starting rate + opens) / (prior weight + shown)
```

For example, a starting rate of 20% with a weight of 10 and two opens in three shown notifications gives (2 + 2) / 13 ≈ **31%**. The raw rate is 67%, but three observations provide little evidence. With more history the observed rate carries more weight.

This is empirical-Bayes-style shrinkage. It uses estimates from broader groups as inputs to narrower ones. The implementation does not fit a full joint Bayesian posterior.

### 2. Estimate minutes lost after opening

[Outcome tracking](engine/counts.py) bounds observed durations and takes their logarithms. The [duration model](engine/pull.py) pools the mean from category to category × state, smooths the variance and samples durations from a **log-normal distribution**.

This accommodates many short visits and an occasional long detour. The policy adds a separate allowance for resuming the interrupted task. That allowance is a configurable assumption.

### 3. Estimate importance from explicit labels

[Worth](engine/worth.py) uses a **logistic score**. It adds hand-set weights for signals such as a priority conversation, group chat, promotional language or urgency in a conversation. A sigmoid converts that sum to a value between zero and one.

The engine blends this starting score with the app's positive and negative labels. For conversations with sender history, it then blends in that sender's labels. This lets two people in the same messaging app earn different estimates. The weights are hand-set, and online learning updates counts.

### 4. Compare 400 possible futures

[Monte Carlo sampling](engine/sampling.py) draws an open probability, a duration and a Worth estimate for each future. It approximates probability uncertainty on the log-odds scale. A fixed bank of shared random draws makes the Python and Kotlin calculations reproducible and easier to compare.

The decision card uses **linearly interpolated percentiles**. P50 is the median, while P10–P90 spans the middle 80% of sampled values. These ranges describe model uncertainty. Their coverage on real users has yet to be established.

### 5. Learn from outcomes without getting stuck

[Online learning](engine/counts.py) keeps counts, sums and squared sums. The twin can update after an outcome or label without retraining a model on a server.

A permanently hidden notification gives the model little opportunity to observe an open. In Auto mode, [constrained ε-greedy exploration](engine/policy.py) occasionally delivers an eligible low-Worth hold. With the example settings, the chance is 10% when the upper Worth estimate is below 0.30. Exploration only changes a hold into a delivery.

### Two learning paths

```mermaid
flowchart TD
    A[Observed outcome] --> B[Phone-wide open rate]
    B --> C[Category]
    C --> D[Category × state]
    D --> P[Next Pull estimate]
    A -->|Opened with duration| T[Update log-duration statistics]
    T --> P
    E[Explicit importance label] --> F[Update app counts]
    E -->|Known conversation sender| G[Update sender counts]
    S[Structural score] --> H[App estimate]
    F --> H
    H --> W[Next Worth estimate]
    G --> W
```

## A decision in numbers

Using the [example profile](contracts/params/twin_params_example.json), each sampled future compares two costs in focus-minute equivalents.

```text
show cost = open probability × (minutes away + resume time)
          + (1 − open probability) × glance cost

hold cost = Worth × delay weight × minutes until release
```

Suppose one draw gives a 40% chance of opening, 5 minutes away, Worth of 0.10 and a break in 20 minutes.

| Calculation | Estimated cost |
| --- | ---: |
| Show now → 0.40 × (5 + 8) + 0.60 × 0.5 | 5.5 |
| Hold → 0.10 × 0.5 × 20 | 1.0 |

Showing costs more than twice as much as holding in this draw. **At least 280 of 400 draws** must satisfy that strict comparison for the example policy to recommend holding. If the break were 60 minutes away, the same draw would give a hold cost of 3.0 and would no longer qualify.

### What can change the action?

- [Delivery overrides](engine/overrides.py) take priority over model scores. They cover user allowlists, recognized calls, alarms, navigation, ongoing activity, configured packages, trusted-source OTPs and qualifying repeat conversations.
- The [core policy](engine/policy.py) delivers in the free state. With the example settings, it also delivers if the approximate 80th percentile of Worth reaches 0.50.
- [Android content rules](app/app/src/main/java/com/pratibimb/app/engine/ContentPolicy.kt) can revise an automatic recommendation. They handle mentions, deadlines, promotions, new-sender links and app-specific message bursts. Repeat-message behaviour therefore depends on the app and profile.

## Privacy and limitations

Live decisions run on the phone. The Android build has no Internet permission. [TrayStore](app/app/src/main/java/com/pratibimb/app/data/TrayStore.kt) encrypts held content with AES-GCM using an Android Keystore key. The optional laptop tools are separate. Choosing Gemini for data generation sends those prompts to an external provider.

This is a **hackathon prototype**. The [demo configuration](app/app/src/main/java/com/pratibimb/app/engine/BuildMode.kt) enables pause cards at a lower threshold. The app currently cancels the original notification before confirming that the encrypted tray was saved. A crash or failed write can lose an item. After a restart, a restored item opens its app because the original tap action cannot be persisted. Use Observe mode when missing an alert would have serious consequences.

## Evaluation

The [red-team runner](agents/redteam_runner.py) exercises the Python reference engine with the example profile on **72 synthetic scenarios containing 145 notifications**. The team assigned the labels.

| Measure | Local rerun |
| --- | ---: |
| Urgent notifications held | 0 / 26 |
| Bait notifications held | 67 / 119 (56%) |
| Bait notifications delivered | 52 / 119 (44%) |
| Spoofed-sender bait delivered | 12 / 12 |

The spoofed-sender cases expose a clear weakness. The urgent sample is small, and these results cover the reference engine only. They do not establish real-world safety, Android behaviour or minutes saved.

The [committed report](eval/redteam_report.md) is older and shows different totals. The [policy comparison](eval/e1_policy_comparison.py) uses simulator ground truth for its adaptive baseline, and the [dashboard](dashboard/app.py) contains static figures. Treat those charts as illustrations. See [data provenance](data/data_notes.md) for public data, literature values and assumptions.

## Developer setup

### Python reference engine and tests

Install [uv](https://docs.astral.sh/uv/) and run from the repository root. The project pins Python 3.12.

```bash
uv sync --locked
uv run pytest -q
uv run python -m agents.redteam_runner --out /tmp/pratibimb-redteam.md
```

Run `uv run ruff check .` and `uv run ruff format --check .` for lint and formatting. The [Android vector test](app/app/src/test/java/com/pratibimb/twin/TwinEngineVectorTest.kt) compares the Kotlin port with [shared test vectors](contracts/test_vectors.json). With Android SDK 35 configured, run `cd app && sh gradlew testDebugUnitTest`.

### Optional Laptop tools

- **Parameter API** — Run `uv run uvicorn server.main:app --port 8000`. Try `GET /health` or `GET /params/student_coder`. The current phone build loads bundled assets.
- **Dashboard** — Run `uv run --with streamlit --with pillow streamlit run dashboard/app.py`. The locked environment omits these packages and Matplotlib, which the plotting scripts require.
- **Synthetic data** — The generated files are committed. To regenerate them, copy [.env.example](.env.example) to a local `.env`, configure Ollama or Gemini, then run the commands below. Regeneration can replace existing data.

```bash
uv run --env-file .env python -m agents.check_llm
uv run --env-file .env python -m agents.persona_agent
uv run --env-file .env python -m agents.text_bank_agent
uv run --env-file .env python -m agents.redteam_agent
```

## Repository map

| Path | Start here for |
| --- | --- |
| [app/](app/) | Kotlin, Jetpack Compose, notification listener, focus controls and tray |
| [engine/](engine/) · [policy/](policy/) | Python reference model and decision parameters |
| [contracts/](contracts/CONTRACTS.md) · [Kotlin port](contracts/kotlin/com/pratibimb/twin/RealTwinEngine.kt) | Shared interfaces, parameter schemas, draw bank and parity checks |
| [data/](data/) · [sim/](sim/) · [fit/](fit/) | Dataset provenance, simulated behaviour and parameter generation |
| [agents/](agents/) · [eval/](eval/) · [dashboard/](dashboard/) | Persona and text generation, adversarial scenarios and experiments |
| [server/](server/) · [tests/](tests/) | FastAPI parameter service and Python regression tests |

## Team

Built for CASCADE ’26 at IIIT Nagpur by **Amogh, Satvik Rastogi, Safal Gupta and [Chandra Shekhar Singhal](https://github.com/CSS270208)**. Development included assistance from Claude.

Feedback is especially welcome on how to measure the cost of returning to a task, how to recognize important messages from unfamiliar senders and how to evaluate the twin with consenting users.
