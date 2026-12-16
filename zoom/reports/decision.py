"""Main priorities, relevant external comparisons and a guide to the research notes."""

from .layout import BOLD, INK, MONO, SLATE, TEAL, L, R, U


def actions(b):
    y = b.section(
        "actions",
        "04   /   Research decision",
        "What to build first",
        "Keep the exact source available. Spend the next research effort on the connection between each question, its missing evidence and the words the reader will actually return.",
        3,
    )
    for num, tag, head, body, link, ref in [
        (
            "1",
            "SCIENCE",
            "Learn the value of the last missing fact",
            "On 228 more novel questions, requesting shorter answers raised F1 by 9.73 points at fixed evidence. Adding selected passages beat matched replacements by 4.36. Yet expanding from 256 to 1,536 words improved 79 answers and hurt 59. A useful reader has to anticipate when a new fact will change the conclusion.",
            "Test on 19 novels",
            "concise",
        ),
        (
            "2",
            "ARCHITECTURE",
            "Separate the answer from its proof",
            "Keep a short answer, exact quotations, a map of linked passages and a route back to the full book. Search beyond the initial list when an important dependency is missing. In the 32-passage test fewer than one in ten four-source questions had complete evidence from the ordered reader. A stopping rule needs a way to ask for a different source.",
            "Find related evidence",
            "paths",
        ),
        (
            "3",
            "ENGINEERING",
            "Improve the part that still dominates",
            "Store changes to a view once. Refine scores only where uncertainty can alter a decision. A new selection algorithm took 1.88 seconds against 4.53 for an exact calculation, preserving every purchase. The text model still has to read those purchases. Measure the combined cost against the cheapest reader of comparable quality.",
            "Refine the calculation",
            "precision",
        ),
    ]:
        b.label(L, y + 3, "0" + num, 15, MONO, TEAL)
        b.label(L + 38, y, tag, 8.7, MONO, SLATE)
        b.label(R, y, link + "  >", 8.7, BOLD, TEAL, "right", link=ref)
        b.label(L + 38, y + 24, head, 13.3, BOLD, INK, limit=U - 40)
        y = b.par(y + 45, body, L + 38, U - 38, 10.05, 14.4) + 9
        b.line(L + 38, y, R, y)
        y += 22
    y = b.callout(
        y - 6,
        "A credible claim requires all three checks",
        "Improve a nested summary against a matched direct reader, cut the cost of 10,000 fresh requests by at least half, and protect difficult questions. Each has a promising partial result. A single system has yet to meet all three.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "PROTOCOL.md   /   RESEARCH.md   /   STATUS.md   /   See the following comparisons for scope"
    )


def comparison(b):
    y = b.section(
        "comparison",
        "04   /   Related work",
        "Where do we stand?",
        "A comparison is strongest when both methods answer the same requests on the same machine. The published figures below are reference points. Teal links open the sources.",
        3,
    )
    items = [
        (
            "Two supporting titles",
            "Beam Retrieval, Table 3",
            "https://aclanthology.org/2024.naacl-long.96.pdf#page=7",
            "The paper reports 97.52% exact retrieval on HotpotQA. Our run of the released checkpoint reached 97.50% on all 7,405 validation pools. The adaptive scorer reached 97.66%. The difference of 0.16 points has a 95% interval from -0.04 to +0.38. The case for fewer calls is stronger than the case for better retrieval.",
        ),
        (
            "Three summary scales",
            "SciZoom, Table 5",
            "https://arxiv.org/html/2603.16131v1",
            "The original paper evaluates generated summaries at three different levels. On 1,044 held-out papers from 2025 our nested quotations score 32.72 mean ROUGE-L. A direct chooser scores 32.65. This difference is uncertain. Word caps, training data and extraction change the task, so the published table is a guide to alternatives.",
        ),
        (
            "Retrieval across 13 tasks",
            "Bekko benchmark",
            "https://huggingface.co/blog/hotchpotch/bekko-static-embedding",
            "Our English NanoBEIR run reproduced the reported 53.71 nDCG at rank 10 for Bekko. The book-trained combination scored 58.33. Removing the event calculation gave 59.31, and a contextual BGE reader reached 62.67. The part that helped on books did not transfer to this test.",
        ),
        (
            "Reviewing forum posts",
            "Xu et al., SIGIR-AP",
            "https://cs.uwaterloo.ca/~jimmylin/publications/Xu_etal_SIGIR-AP2026.pdf#page=7",
            "A large 30B model with 200 dense proposals reports 49.6 across 12 communities. Our numerical field and a 32M reviewer scored 35.58 across nine communities with 32 proposals and a reduced review budget. These scores answer different questions. Our matched simple priority reached 35.65.",
        ),
    ]
    for i, (tag, label, url, desc) in enumerate(items):
        b.label(L, y, tag, 12.1, BOLD, INK)
        b.label(R, y, label + "  >", 9.35, BOLD, TEAL, "right", link=url)
        y = b.par(y + 20, desc, pt=10.05, leading=14.5) + 9
        if i < 3:
            b.line(L, y, R, y)
        y += 21
    y = b.note(
        y - 9,
        "For calibrated risk, adaptive retrieval, prompt compression, long-context caching and more external controls, see RESEARCH.md. Only cited protocols with the same inputs permit a speed comparison.",
    )
    b.stop(y)
    b.foot(
        "Local runs   /   duet_train_test.csv   /   ladder_test.csv   /   nano.csv   /   flip_test.csv"
    )


def notes(b):
    y = b.section(
        "notes",
        "04   /   Methods and references",
        "How to read the evidence",
        "The rest of the report follows the experiments that changed the design. Each page names its evidence files. Open the linked study guide for a shorter path by topic.",
        3,
    )
    y = b.two(
        y,
        (
            "What counts as success",
            "Completion requires every marked source. Coverage gives partial credit. Source hit asks whether a paragraph ID is right. Answer F1 compares normalized words to references. ROUGE-L uses the longest common subsequence. None of these guarantees factual accuracy.",
        ),
        (
            "What counts as a saving",
            "A replay uses stored model replies to test a policy. Live timings pay for the model calls actually made. A ratio above one means the numerator took longer. Setup, eligible populations, batch sizes and model loading conventions follow the named experiment.",
        ),
    )
    y = b.heading(y + 17, "Uncertainty and repeated experiments")
    y = b.par(
        y,
        "Intervals usually resample paired books, articles, documents or tasks. They describe the measured sample and metric. Selecting among many later alternatives can overstate a gain. We identify exploratory comparisons, keep the first results and compare with stronger alternatives as they become available.",
        pt=10.3,
        leading=15.1,
    )
    y = b.heading(y + 19, "Selected primary sources")
    for a, c in zip(
        [
            ("SQuAD", "https://rajpurkar.github.io/SQuAD-explorer/"),
            ("HotpotQA", "https://hotpotqa.github.io/"),
            ("MRQA shared task", "https://github.com/mrqa/MRQA-Shared-Task-2019"),
            ("NovelHopQA", "https://aclanthology.org/2025.emnlp-main.1328/"),
            ("SciZoom data", "https://huggingface.co/datasets/hanjang/SciZoom"),
            ("ContractNLI", "https://aclanthology.org/2021.findings-emnlp.164/"),
        ],
        [
            ("DensePhrases", "https://arxiv.org/abs/2012.12624"),
            ("DeFormer", "https://aclanthology.org/2020.acl-main.411/"),
            ("Adaptive-k", "https://aclanthology.org/2025.emnlp-main.1017/"),
            ("Ettin rerankers", "https://huggingface.co/blog/ettin-reranker"),
            (
                "NanoBEIR English",
                "https://huggingface.co/datasets/sentence-transformers/NanoBEIR-en",
            ),
            ("BEIR", "https://arxiv.org/abs/2104.08663"),
        ],
        strict=True,
    ):
        for x, (tag, url) in ((L, a), (L + 258, c)):
            b.label(x, y, tag + "  >", 9.45, BOLD, TEAL, link=url)
        y += 19
    y = b.callout(
        y + 5,
        "Reproduce or inspect a result",
        "Start with STATUS.md and the offline Vectorai-Zoom.html. Follow the evidence notes to the CSVs, derivations in THEORY.md and individual protocols. REPRODUCE.md records the commands. CLARIFICATIONS.md lists changes and reruns.",
    )
    b.label(L, y + 24, "Open the guide to the experiments  >", 10.5, BOLD, TEAL, link="guide")
    b.stop(y + 25)
    b.foot("Vectorai   /   Local study 03   /   The project and benchmark authors are independent")
