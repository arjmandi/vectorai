# Freeze the article writers before opening their public grades

[Selection rule](FLOWS-CONTROL.md) · [Prices](FLOWS-READ.md) · [Operations](FLOWS-SERVE.md) · [Uncertainty](FLOWS-CONTRASTS.md)

All six final checkpoints have been compared on a training control panel of **8,335** questions in each release of 2Wiki. No new development grade for these writers has been computed. Development support results for the earlier reader are known. The ungraded predictions for the subsequent comparison may already exist on disk. A matching roster across editions does not supply two independent samples.

We compare one exact aligned quotation for every requested article, including the correct role, without substituting a previously observed phrase. No tie-break was necessary.

| Final writer | April position % | December position % | April support EM % |
|---|---:|---:|---:|
| Flow, width 64 | 80.68 | 84.98 | 91.19 |
| Local, width 64 | 80.01 | 84.21 | 90.74 |
| Flow, width 128 | 81.91 | 86.29 | 91.61 |
| Local, width 128 | 81.06 | 85.53 | 91.34 |
| **Six-layer attention, span** | **83.48** | **88.03** | **92.33** |
| Six-layer attention, line | 18.01 | 18.24 | 92.29 |

**Locked choice.** Use `span-3` as the high-accuracy writer in both editions. Keep `flow64-4` as the inexpensive primary. The suffix is the fitted pass. The 128-unit flow has six layers. A writer trained to locate a sentence can be good at support while failing on the precise words. Keep all six, the third-pass comparison, matched local alternatives, prior-quotation controls, multiple values, support constraints, numerical variants, all price comparisons and the predeclared service arms unchanged. The main multiple-value threshold stays at 0.50. The 5% joint policy remains the primary incremental charge. The best **measured** sufficiently accurate alternative determines the actual service target.

[April controls](results/fact_apr_control_final.csv) · [December controls](results/fact_dec_control_final.csv) · [April combinations](results/fact_apr_control_combine.csv) · [December combinations](results/fact_dec_control_combine.csv)
