# Can we use the experiment modules together?

**Sixteen native classes loaded in both orders in one process.** An isolated pair-by-pair build also passed all 38 import orders for 19 pairs with shared names. Combined use previously triggered duplicate-type exceptions in two new pairs and nine earlier pairs. A process using only one of those modules could run its own measurements normally.

Some independent C++ implementations use the same local name, such as `Index`, but take different inputs. The affected pybind11 registrations now use `py::module_local()`. The [regression test](../tests/test_native_coexistence.py) removes just this option and, for the two new modules, their one comment. It verifies the original source bytes by SHA-256. No formula, constructor argument, method, evaluation rule or historical numerical result changed.

| Shared class | Revised bindings | Other classes in the combined test |
|---|---|---|
| Index | [LATCH](../native/latch.cpp), [novel index](../native/novel.cpp), [RECIPROCAL](../native/reciprocal.cpp) | WATER |
| Forest | [RIVER](../native/river.cpp) | SPRUCE |
| Reader | [GLIMPSE](../native/glimpse.cpp) | VERTICES |
| Tree | [FANS](../native/fans.cpp) | RATES |
| Solver | [KAPOK](../native/kapok.cpp) | HARMONIC |
| Planner | [MORINGA](../native/moringa.cpp) | OREGANO |
| Page | Already local in MULBERRY | FENNEL |

The earlier six sources can be compared at [the preceding release](https://github.com/arjmandi/vectorai/tree/7446566e8d608c9aebc14f4ac0caca316f0899bd/zoom/native). Five earlier manifests, FANS, GLIMPSE-READER, LATCH, RECIPROCAL-SAMPLE and RIVER-SERVICE, update only those native source checksums. The novel index has its own compiler. The original hashes for all eight sources remain in the test. The first MORINGA display run started before this compatibility update. Its independent repeat uses the new build and compares every retained screen and numerical certificate.

The 18-file combined suite ran twice, with 424 passes per run on Python 3.13. The one skip is the Python 3.12 Apple arm64 wheel test. Its dedicated five-test suite passed separately on the required 3.12 environment with a single numerical thread. A preliminary attempt with the wrong thread environment correctly failed the environment check. This change addresses importing several source readers or control solvers together. It supplies no service speedup claim.
