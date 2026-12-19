"""How the relation graph stores coherent answers at all prices."""

from .layout import BOLD, DARK, LINE, MONO, RUST, TEAL, L, R, U


def transfer(b):
    y = b.section(
        "sentenceTransfer",
        "O   /   From sentences to documents      01",
        "The cost of reading too little",
        "The small writer can propose a correct director and then name that person as the film's father. We asked every supported question about every entity on 500 articles. We told all readers which names refer to the same entity.",
        0,
    )
    y = b.heading(y, "Can the two names even meet?")
    x = L + 148
    width = R - x - 62
    for label, number, color in (
        ("All relationships", 5949, DARK),
        ("Same sentence", 2881, TEAL),
        ("In proposed quotations", 1529, RUST),
        ("Correct at old cutoff", 1014, RUST),
    ):
        b.label(L, y + 13, label, 9.5, limit=x - L - 3)
        b.box(x, y + 3, width, 12, LINE)
        b.box(x, y + 3, number * width / 5949, 12, color)
        b.label(R, y + 13, f"{number:,}", 10.3, MONO, DARK, "right")
        y += 25
    y = b.note(
        y + 8,
        "21 supported properties, 9,779 entities and 205,359 requests. Both names appeared together in fewer than half of all true claims. Even perfect scoring of those claims would cap F1 at 65.25.",
    )
    y = b.heading(y + 16, "What reached the reader?")
    y = b.table(
        y,
        [U - 221, 64, 74, 83],
        [
            ["Model", "F1", "Complete", "False / 1k"],
            ["Old quotation writer", "8.22", "15.74%", "83.32"],
            ["Same, new price", "10.38", "9.77%", "24.95"],
            ["Score every object in the sentence", "10.43", "9.65%", "23.93"],
            ["Same objects, local model", "9.04", "10.13%", "35.43"],
            ["Read the whole article", "82.53", "73.39%", "2.31"],
        ],
        height=23,
        emph=(5,),
    )
    y = b.note(
        y + 14,
        "Complete requires every object and no others on the 4,987 requests with an answer. False counts responses per thousand empty requests. The last four rows set one price each on development.",
    )
    y = b.callout(
        y + 8,
        "A transfer failure",
        "The small writer was trained to answer one property question about a sentence. The larger one was trained for document relationships. Neither the size of the network nor the length of the input alone can explain the entire gap.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/EDGES.md   /   edge_sentence_test.csv   /   edge_sentence_test_inputs.csv")


def consistency(b):
    y = b.section(
        "articleField",
        "O   /   From sentences to documents      02",
        "Which answers must agree?",
        "If a reader says two people are siblings, asking about them in reverse order should yield the same claim. Other relationships carry the same obligation in just one direction.",
        0,
    )
    y = b.heading(y, "A rule for every level of detail")
    y = b.par(
        y,
        "A published model scores relationships using attention to the words shared by two entities. We calibrated these scores with development data. On the original release, we kept 28 companion rules that held on every training instance with at least 25 examples.",
    )
    y = b.par(
        y + 5,
        "Let a be a vector of what we think the individual facts are worth. Move toward a while ensuring no fact has a higher release value than anything it requires. The equilibrium u is the closest feasible vector in squared distance.",
    )
    y = b.callout(
        y + 7,
        "One vector, every price",
        "Keep the claims whose values in u exceed the current price. Together they maximize total estimated benefit minus the cost per claim, subject to all the rules. As the price falls, every old fact stays visible. A new fact always brings its companions.",
    )
    y = b.heading(y + 25, "Three views of the original Re-DocRED articles")
    y = b.table(
        y,
        [U - 343, 64, 66, 61, 62, 90],
        [
            ["View", "Facts", "Precision", "Recall", "F1", "Complete"],
            ["Short", "9,204", "95.77%", "50.52%", "66.15", "43.63%"],
            ["Selected", "16,219", "81.84%", "76.07%", "78.85", "65.75%"],
            ["Review", "20,950", "70.27%", "84.38%", "76.68", "68.27%"],
        ],
        emph=(2,),
        height=24,
    )
    y = b.note(
        y + 13,
        "All 96 properties. The complete response rate covers only the 12,607 requests with recorded answers out of 938,784 possible requests. Always refusing would give 98.66% accuracy overall.",
    )
    y = b.par(
        y + 9,
        "The chosen view supplied 1,741 complete lists on 3,204 requests with several answers and issued 1,729 replies on empty slots. The broader review added over 1,400 correct claims, alongside more than 3,200 new errors.",
    )
    b.stop(y)
    b.foot("THEORY.md   /   Sections 385 to 388   /   edge_original_test.csv   /   EDGES-PLAN.md")


def editions(b):
    y = b.section(
        "articleVotes",
        "O   /   From sentences to documents      03",
        "Two conventions, one source",
        "The expanded release of the same 500 articles adds 4,796 claims and removes none. A strong result on this edition might reflect the rule for adding claims as much as the reader's understanding.",
        2,
    )
    y = b.heading(y, "Micro F1 on relationship triples")
    y = b.table(
        y,
        [U - 248, 66, 60, 62, 60],
        [
            ["Reader", "Original", "Breaks", "Revised", "Breaks"],
            ["Released model", "77.80", "106", "68.09", "4,505"],
            ["Recalibrate one cutoff", "78.17", "110", "68.63", "4,643"],
            ["Apply rules to raw chances", "78.20", "0", "79.87", "0"],
            ["Learn contextual chances", "78.81", "128", "80.44", "315"],
            ["Pass chances to companions", "78.81", "0", "80.52", "0"],
            ["Add types, then propagate", "79.04", "0", "80.49", "0"],
            ["Constrained field", "78.85", "0", "80.42", "0"],
        ],
        height=22,
        emph=(7,),
    )
    y = b.note(
        y + 14,
        "Breaks count violated implications including transitive consequences. Every learned reader received 500 labeled development documents. The conventional F1 and Ign F1 matched the public scorer.",
    )
    y = b.two(
        y + 14,
        (
            "What the field changed",
            "Its gain over the released model was 1.05 points [0.55, 1.54] on the original. Against the same chances without the constraints, the gain was 0.04 [-0.10, 0.17].",
        ),
        (
            "Why twelve points vanished",
            "The field gained 12.33 points on the revised task but lost 0.10 against simple propagation [-0.29, 0.08]. The expanded field scored just 69.97 under the original labels.",
        ),
    )
    y = b.callout(
        y + 12,
        "How far from a published result?",
        "Xu and colleagues report 82.13 F1 using TTM-RE with a larger backbone and a different loss. Our 78.85 is below that. The guarantee here is that linked answers agree at all prices. The reference itself violated one of the original rules.",
    )
    b.label(
        L,
        y + 17,
        "ATGL, ACL 2026     /     Table 2",
        8.5,
        BOLD,
        TEAL,
        link="https://aclanthology.org/2026.acl-long.1603.pdf#page=6",
    )
    b.stop(y + 18)
    b.foot("evidence/EDGES.md   /   edge_original_effects.csv   /   edge_expanded_effects.csv")


def occlusion(b):
    y = b.section(
        "occlusion",
        "O   /   From sentences to documents      04",
        "What if one sentence disappears?",
        "We removed one sentence at a time from 500 articles. The full model changed its claims on 2,655 of 3,947 requests. Simply copying the earlier answer still earned 96.21 F1 on the claims. It missed every change.",
        2,
    )
    y = b.heading(y, "Grade only the additions and losses")
    y = b.par(
        y,
        "We kept the positions of the surviving words and scored only pairs of entities still present. A small model forecast the effect of removing part of the attention in each layer. We then decided which requests deserved an entirely new reading.",
    )
    y = b.table(
        y + 3,
        [U - 257, 78, 59, 46, 74],
        [
            ["Full reads after the original", "Precision", "Recall", "F1", "Complete"],
            ["0, copy", "n/a", "0%", "0", "32.73%"],
            ["0, predict", "43.90%", "56.23%", "49.31", "26.05%"],
            ["986", "83.80%", "70.66%", "76.67", "55.36%"],
            ["1,973", "96.58%", "85.73%", "90.83", "77.86%"],
            ["2,960", "99.66%", "96.10%", "97.85", "93.49%"],
            ["3,947", "100%", "100%", "100", "100%"],
        ],
        height=22,
        emph=(4,),
    )
    y = b.note(
        y + 14,
        "Complete requires a perfect set of claims for one request. At half the calls we still missed 1,077 changes. The model added 229 false changes and returned a wrong set of claims 874 times.",
    )
    y = b.two(
        y + 15,
        (
            "With the answers in advance",
            "For the same provisional answers, a perfect allocator could reach 95.52 F1 at half the calls. Its recall would be 94.59%. Maximizing recall alone would reach 95.48%.",
        ),
        (
            "With a simpler reader",
            "At the same cost in calls, using only the mass of attention alongside the other inputs gave 90.73 F1. The adjusted gain of 0.11 points had an interval of -0.74 to +0.84.",
        ),
    )
    y = b.callout(
        y + 14,
        "Why dependencies matter for a reusable answer",
        "A model can reconstruct the next attention output exactly when the other inputs to that layer are frozen. Removing a sentence also changes those inputs in subsequent layers. A local derivative cannot account for all of that motion on its own.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/OCCLUSION.md   /   occlusion_test_estimates.csv   /   Theory 390-391")


def citations(b):
    y = b.section(
        "citations",
        "O   /   From sentences to documents      05",
        "What does the sentence prove?",
        "A fact may be stated twice in one article. Removing either sentence may have little effect on the model. That same sentence could be just the evidence a reader needs. We checked human source labels separately.",
        0,
    )
    y = b.heading(y, "Where would you look first?")
    y = b.table(
        y,
        [U - 188, 91, 97],
        [
            ["Ranking of candidate sentences", "Cited first", "In first three"],
            ["First in article", "70.50%", "86.91%"],
            ["Count of relevant mentions", "79.02%", "94.41%"],
            ["Pair attention alone", "69.34%", "95.43%"],
            ["Actual change in the model's score", "71.30%", "91.22%"],
            ["Predict change without attention", "81.81%", "95.96%"],
            ["Predict change with pair attention", "83.36%", "97.07%"],
            ["Predict change with the field", "82.30%", "97.38%"],
        ],
        height=23,
        emph=(6, 7),
    )
    y = b.note(
        y + 14,
        "2,254 eligible claims, 17,243 candidate sentences and 379 articles. No human sentence labels entered the intervention predictors. A passage without a mark could still give useful evidence.",
    )
    y = b.heading(y + 16, "The denominator matters")
    y = b.par(
        y,
        "Of 17,448 reference claims, 9,901 lacked sentence labels, 1,186 were missed at the start and 4,093 had no eligible marked sentence. Fourteen gave no real choice. Only 400 of the remaining 2,254 claims changed under any allowed deletion.",
    )
    y = b.par(
        y + 3,
        "The field put the marked source first on 292 more claims than raw pair attention. The adjusted gain was 12.95 points [8.42, 17.90]. A trained predictor using pair attention found another 24 first citations. Sensitivity to an edit and usefulness as a citation are different tests.",
    )
    y = b.callout(
        y + 10,
        "A precise comparison",
        "DREEAM trains document attention using evidence supervision. Here the target is how one released reader responds when text is hidden. The human labels are a separate test on a restricted subset of claims.",
    )
    b.label(
        L,
        y + 21,
        "DREEAM, EACL 2023     >",
        8.85,
        BOLD,
        TEAL,
        link="https://aclanthology.org/2023.eacl-main.145/",
    )
    b.label(
        L + 173,
        y + 21,
        "Attention is not Explanation, NAACL 2019     >",
        8.85,
        BOLD,
        TEAL,
        link="https://aclanthology.org/N19-1357/",
    )
    b.stop(y + 23)
    b.foot("evidence/OCCLUSION.md   /   occlusion_test_human.csv   /   occlusion_test_eligible.csv")
