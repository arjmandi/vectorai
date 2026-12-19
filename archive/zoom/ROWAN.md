# Can we tell which words a short reader will still need?

[Earlier token windows](evidence/FOCUS.md) · [A gradient inside one attention head](ELM.md) · [Reading a queue of questions](evidence/QUEUE-LIVE.md) · [Training sources](DISTILL.md)

An answer may be two words. A date elsewhere in the paragraph can determine whether those words describe a proposal or a completed event. A small reader needs two forecasts. **Where is the answer likely to appear? Which other words change it?** The second forecast is the new question.

### 1. Science

Work with the released [MiniLM reader](https://huggingface.co/deepset/minilm-uncased-squad2). Preserve its exact wordpiece positions. Add $u_{\ell i}$ to the attention logits of passage key $i$ for every query and every head in layer $\ell$. A zero gives the usual model. A large negative value removes that word as a source of context. Nothing forces us to remove its output row at the same time. This lets us measure damage to the context separately from restricting the possible answer locations.

Let $D$ denote the original legal passage positions, 0 the no-answer position and $Y_{ir}$ the final score at token $i$ for $r$ equal to start or end. Use the smooth evidence function

$$
A(u)=\sum_{r=1}^2\left[T\log\sum_{i\in D}\exp(Y_{ir}(u)/T)-\tfrac12 Y_{0r}(u)\right],
\qquad T=0.8 .
$$

This surrogate allows any pair of endpoints and separates the no-answer score. The deployed decoder still requires an ordered span of at most 30 wordpieces. Compute **all** $g_{\ell i}=\partial A/\partial u_{\ell i}$ by reverse differentiation through the complete teacher. A position might change the answer directly, or indirectly by changing another position several layers before that position is used. Compute two scores for each word,

$$
b_i(S)=\sqrt{\left(\sum_{\ell\in S}g_{\ell i}\right)^2+\sum_{\ell\in S}g_{\ell i}^2}
$$

using all twelve blocks and then only the final six. Their squares describe the first-order mean square error for a shared perturbation plus independent perturbations at the selected layers. Their signs matter separately when several words are suppressed together. We expect small changes to be more faithfully predicted than deleting many words.

Check derivatives by finite differences on an actual reader, conservation under adding a common log weight in a layer, and the equality of outputs at retained positions with physically omitting disabled rows. Compare a separate explicit attention calculation to the ordinary forward call. Use binary32 for reference tests. Quantify numerical differences in binary16. Separate the true effect of decreasing a gate from the linear forecast.

### 2. Limits with the teacher's own signals

Use 1,024 requests from the *tune* title group, ordered by an independent hash of their identifiers. Give each its annotated paragraph and the highest ranked different paragraph among the earlier retrieval results. This diagnostic intentionally supplies the answers of the full reader for deciding a shorter read. Its costs cannot be claimed as inference savings. It provides training guidance without trying the eventual evaluation cases. Keep *check*, development, adversarial and the three large queue groups separate.

At 25%, 50% and 75% of the available document words, rounded up, always keep the complete request including special tokens and preserve the original positions. Require exact agreement of both selected endpoints with the full model, with the original 30-token limit including any intervening suppressed words. Also measure whether both endpoints are even expressible, evidence change for the same endpoint pool and evidence change when only surviving outputs are allowed. Diagnose active contexts by physically shortening the sequence and comparing with the intact original probes. At 50% additionally test weak and intermediate suppressions of the proposed removals. Report the first-order prediction and the observed change separately.

Use a uniform random subset, a window centered on the winning endpoints, the endpoint probabilities alone, mean received attention, the influence score alone and two matched mixtures. Each mixture devotes 55% to the endpoint probability average, 45% to normalized context scores from either attention or influence. The **primary contrast** is the latter pair at 50%. Require a positive paired 95% lower bound on the improvement in exact endpoint agreement to claim a benefit over the matched attention routing. Resample whole articles with 10,000 draws. Report the other budgets, passage types and scores descriptively even on failure. As a calibration check, vary the amount of suppression through 0.02, 0.5 and 8 log units. A local derivative cannot guarantee a good choice at the endpoint.

### 3. What would count as real savings?

Generate supervision on *fit*, *spare*, *extra* and *stress* only, the four earlier calibration groups. Store numerical responses, together with the separate endpoint scores and timing. A candidate for live use must predict what to retain from a new question and stored document features, **before** paying for the large reader's outputs. Any teacher access at service time must be charged. Separate teacher computation, student training, collection preparation, the first question and the cost of subsequent distinct questions. Compare the earlier system and simple controls given equivalent implementation improvements.

The important previous work includes [DeFormer](https://aclanthology.org/2020.acl-main.411/), [TR-BERT](https://aclanthology.org/2021.naacl-main.463/), [length-adaptive transformers](https://arxiv.org/abs/2010.07003), [learned token pruning](https://arxiv.org/abs/2107.00910) and [attribution-driven pruning](https://proceedings.nips.cc/paper_files/paper/2025/hash/4b9d42d1105cd1e4fb64ab96a1f4b8b6-Abstract-Conference.html). These systems vary in training, architecture and tasks. This study tests a specific whole-reader derivative and compares measurements on the same passages. It cannot certify a ranking against an implementation that was never run.
