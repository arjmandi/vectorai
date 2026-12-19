# What a Vectorai record should let a reader do

[Hypothesis](HYPOTHESIS.md) · [Decision rules](PROBLEM.md) · [Configuration weights](CONFIGURATIONS.md) · [Original application study](archive/APPLICATIONS.md)

The first three applications have strict acceptance tests in priority order. The other seven specify what a future evaluation must measure. All ten have [working selection profiles](configurations.json). The [controlled study](gate1/machine/RESULTS.md) tests preferences on stories, with limited substitutes for real use. **No application has passed its full external evaluation.**

## 1. Semantic zoom

**Ask once. Expand the same answer from a short explanation to context to exact source wording.** Use one immutable record and the same question at **48, 112 and 224 whitespace words**. Retain earlier source positions in each expansion. Verify literal spans, roles, qualifiers and negation. Score answer correctness, complete supporting evidence, nesting and source accuracy. A longer answer can still omit what matters.

Compare to the strongest relevant direct system at each allowance. Require a positive paired 95% lower confidence limit at every level and on the across-level mean. Report a simultaneous check across levels. A budget redistributed over other queries is a different experiment. [First-round findings](archive/CONTRIBUTIONS.md#2-semantic-zoom)

## 2. Drastically cheaper repeated inference

**Write a manual once and answer 10,000 fresh requests per collection.** Count all work from the same starting inputs. For system $s$ and $Q$ requests, use the measured service cost

$$
T_s(Q)=T_{\mathrm{write},s}+
\sum_{j=1}^Q \big(T_{\mathrm{retrieve}}+T_{\mathrm{field}}+
T_{\mathrm{read}}+T_{\mathrm{verify}}+T_{\mathrm{format}}\big)_{s,j}.
$$

Include encoding, design selection and fitting in the write charge. Include all source access, checks, fallbacks and delivery. Where operations overlap, measure elapsed wall time and report the schedule. Match hardware, batching and information access. No free answer caches or hidden correct passages.

Require $T_{\mathrm{direct}}(10000)/T_{\mathrm{Vectorai}}(10000)\ge2$ against the **cheapest qualifying** direct policy. Report strict no-loss and one-point tolerance separately on both answer F1 and located source accuracy. Record setup, marginal cost, tail latency and the number of requests needed to break even. In the [earlier queue study](archive/zoom/evidence/QUEUE-LIVE.md), a 4.61× comparison to eight reads became 0.999× against the fastest qualifying rival.

## 3. Adaptive computation

**Spend extra work only where it improves the decision.** Use available confidence or uncertainty to decide whether to stop, read deeper, refine a region or request another packet. Log the evidence available at the time of each decision. Keep withheld answers out of the policy.

Require a positive paired gain over the best fixed depth or query-independent mixture at the same mean work, **at least 2× fewer expensive reads** at the matched quality floor, and measured service time including the decision procedure. Check hard cases, false early commitments, shuffled work assignments and transfer. A cheap rule that gives the same answer most of the time can still fail on denials and exceptions. [First-round findings](archive/CONTRIBUTIONS.md#4-adaptive-computation)

## 4–10. Further applications

| Application | What the reader should be able to do | Decisive external test and comparison |
|---|---|---|
| **4. Long-range reasoning** | Connect a premise, an exception and a consequence hundreds of pages apart. | Grade the answer and every supporting span by distance. Swap a distant premise and require the right change. Match a long-context reader and a multi-passage system on available source information. |
| **5. Long-context memory compression** | Keep more usable books on a constrained device. | Sweep length and deployed bytes at a fixed quality floor. Record the longest useful context, rare-fact retention, public weights and peak live memory against static compression. |
| **6. Traceable knowledge generation** | Expand a claim to the exact passage, source and qualifiers behind it. | Verify source identity, offsets, wording and entailment. Count unsupported answers and abstentions. Compare with a source-preserving index, charging all text and provenance on each side. |
| **7. Progressive information transmission** | Read a useful first packet, then receive more detail without retransmitting it. | Decode actual prefixes independently. Compare fidelity, revisions and time to the first correct answer at cumulative byte totals against separate encodings and a progressive static codec. Include installation costs. |
| **8. Semantic version comparison** | Find changes in meaning after extensive rewording. | Independently encode both versions. Distinguish paraphrases from reversals, additions, withdrawals and role swaps. Grade paired locations and change precision and recall against direct comparison. Price any shared previous version. |
| **9. Persistent AI memory** | Recover both the current decision and an earlier decision as of a given time. | Stream sessions, corrections and deletions. Compare against a versioned memory store on chronology, speaker identity, stale answers, deletion effects and bytes rewritten per update. |
| **10. Large-scale knowledge synthesis** | Summarize conclusions across thousands of works while keeping disagreements traceable. | Compare with direct per-source aggregation. Count agreements, exceptions and contradictions. Check minority claims and citations as the collection grows. Include source directories, update costs and per-query latency. |

### How to interpret a result

The [configuration study](gate1/machine/CHOICE.md) uses distant recurrences as a proxy for links, successive changes for revisions and last occurrences for memory. Similar attribute histograms can hide opposite claims. The [controlled edit study](gate1/EXCEPTION-RESULTS.md) tests a narrower causal question with real changes to the stories. It cannot certify document comparison in a new domain.

Use each application’s external test for a claim about that application. Match sources, storage, compute, model access and evaluation populations. Count any separately written records needed by different uses. Report failures and uncertainty under the [evidence standard](PROBLEM.md#evidence-standard). The [first-round protocol](archive/zoom/GOALS-UPDATE.md) records the source of the three priority thresholds.
