# Can we compute the first proposal more cheaply?

[Proposal used by the queue](CONDUIT-READ.md) · [One exchange](JUNCTION.md) · [Cost of waiting](evidence/RELEASE.md) · [MLX implementation interface](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)

Keep the 193,134 parameters, original paragraph and two temperatures of the trained one-exchange reader. Change the calculation in three places.

1. Work with the common question attention and a per-group coefficient, avoiding four separately materialized tables. Keep the original question and passage states.
2. Instead of a serial pass on the host, eliminate alternating passage positions and reconstruct them in parallel on a device. Use only additions of nonnegative terms to compute the new masses and conductances. Test both a full-precision network and a mixed-precision one. The path arithmetic uses binary32. Compare the host solve on the same input.
3. Compute each end distribution, the two highest scores and the uncertainty measurements from moving sums and a small set of intervals touching the chosen words. Count all spans with width at most 30. Compare against both explicit arrays and compiled pair-by-pair enumeration. The original maximum uses binary32 sums of binary16 scores. Keep the first position on a tie.

## Test order

Use the previous 3,072 design questions. Run the frozen PyTorch model once in the old batches and require its proposals and all 24 original measurements to match the earlier archive. Retain the model inputs, logits and participant-level answers locally. For the distribution test, reuse the same logits. After a warmup, measure five shuffles of the three implementations with seed 81037. Include conversion, decoding and computation of every requested feature. Report maxima, median times and changes in the trained price or the queue's decisions. Compare with the faster compiled control as well as the original numerical arrays.

For the network comparison, keep the same grouping. After checking short, irregular and extreme path systems against a reference, run the four combinations of network precision and solver. Compare against the original one-exchange proposals, prices, masks, order of acquisitions and selected code. Also report differences in **actual source coordinates** at zero purchases. Report every difference even if it is caused by floating-point arithmetic. Perform a separate host-only rehearsal of the full-precision calculation before the device runs. Include preparation as a separate item. Charging a device comparison requires a synchronized output. Compare the actual reader on these requests against the earlier PyTorch method, after warmup. Setup and tokenization of a new collection belong in the separate end-to-end experiment.

These are method-development inputs. We already measured intermediate calculations on synthetic logits and 432 familiar questions. The earlier rehearsal on the processor found identical start and end positions for all 432 exchange proposals, with differences in some of the other features. No result here establishes quality on other documents. The numerical proof addresses exact arithmetic. Only the comparison of paid requests tests sensitivity to the implemented precision.
