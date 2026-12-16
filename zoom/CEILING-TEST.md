# Tests of the additional inspection bound

[Original question](CEILING.md) · [Derivation](CEILING-PROOF.md) · [Small exact implementation](src/ceiling.py) · [Test cases](tests/test_ceiling.py)

The first 80 unit tests passed before fixing the samples below. They included small examples generated from seeds 0 through 55 and exact checks of both the posterior and the reference-measure solutions. This study has no scores on real questions. It tests a calculation for a predicted reward.

## Accuracy and useful stopping

Use [the fixed finite family](src/ceiling_cases.py) with new seeds 6000 through 6031. Vary the number of addresses over two, three, four and five, the number of responses per address over two and three, and compare equal fees with the unequal fees from the same random draws. Use prices 0, 1/256, 1/64, 1/16, 1/4 and 1. This gives 3,072 rows. Keep all ties. Evaluate the original posterior and the transformed Bellman solution, compare their exact action sets including stopping, verify the independent price certificate and compare with directly solving the resulting independent problem. Check ordinate order and each upper inequality. Record the unused gap and the number of provable stops, as well as comparison with charging just the minimum remaining density plus the item's compulsory mass. Include a case with rewards in the upper problem sharing the same fallback and a case where revealing the current favorite can eliminate it.

For each row compare exact integration with 1, 2, 4, 8, 16, 64 and 256 equal intervals in the new coordinate. Require a valid upper and lower value, and compare with the exact optimization gap. The site family deliberately includes repeated numerical values and an uninformative subfamily. It does not simulate the frequency or difficulty of questions in a language task.

## Tree, recurrence and independent verification

At each threshold build the complete sequence of maximizing prefixes. Check the quadratic recurrence, a greedy order and exhaustive enumeration on small inputs. Include all value and drop assignments in the three-element alphabet 0, 1, 2 through five addresses if feasible. Tie order is smaller drop, then smaller original address. Also check increasing extremes, permutations, negative linear coefficients for the price comparison, and input rejection.

For a proposed final permutation and slope sequence, delete items in reverse order of the insertion key. Maintain a linked list of remaining ranks and a Fenwick tree of removed counts and weights at their **final** positions. For a surviving item subtract from its final slope the weights already removed to its left. Those are exactly the suffix updates caused by subsequent insertions. The counts give its rank at the time. For the item now being removed verify that its recovered slope is its value plus its current zero-based rank times the current weight. Check that the adjusted predecessor is at least the inserted value and the adjusted successor is strictly smaller. These checks reverse the two inequalities of binary insertion. By induction from an empty list they verify all the sorted searches without constructing the balanced tree again. This checker has its own time and memory. It should detect a changed rank, tie, or intermediate slope.

## Scale and arithmetic

Use $n=2^k$ for $k=3,6,9,12,15,18,20,22$. Each address has prior $1/(2n)$, leaving half the probability outside. At normalizing mass one, use the same incumbent $12/(32\cdot 2n)$, unit fees and price $8/(32\cdot 2n)$. This is a slice with a current observed option. Use 16 equally likely null replies. For integer $D_i$ from zero through 64, set the first eight likelihood ratios to $1-D_i/64$ and the remaining eight to $1+D_i/64$. Conditional paid rewards are $R_{ij}/32$ with integer $0\le R_{ij}\le 32$. Initial local rewards are zero. Generate the integer columns reproducibly and stream the outcomes. For every $i$ define
$$
H_i=\sum_j [(64\pm D_i)R_{ij}-64\cdot12]_+ .
$$
Multiply all terms by $4n^2\cdot32\cdot64\cdot16$. This gives exact input coefficients $v_i=2n H_i$ and $w_i=8\cdot16 D_i$. The slope penalty per check at density one in these units is $8\cdot 2n\cdot64\cdot16$. Compute the critical density and the best excess at one. Use checked integer bounds for the whole table, and wider integers for comparisons of ratios. Avoid allocating any quadratic table for large sizes. Measure the quadratic time reference at sizes up to 32,768 and check every prefix it emits.

Count outcomes, tree visits and rotations, report program array payloads and wall times with the model-free input construction and independent check separate. Use one computation thread at low priority while the book evaluation is running. Run three repetitions through $2^{18}$, once for each larger case. Preserve the largest feasible result if a resource limit prevents the last one. No conversion of these costs to a token service speed ratio is valid.
