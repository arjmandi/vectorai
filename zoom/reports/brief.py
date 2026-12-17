"""Build the decision brief and its indexed experiment supplement from the frozen results."""

from importlib import import_module

from .layout import OUT, Book

SECTIONS = (
    ("overview", "cover index example mapping law resolution"),
    ("findings", "summaries edits novels price"),
    ("costs", "service bookcost allowance shift pairs"),
    ("books2", "belief reread deployment"),
    ("decision", "actions comparison notes"),
    ("reading", "guide paths cert widths space gallery turn motifs"),
    ("extracts", "ladder changes subview quotes subsets"),
    ("panels", "separate mesh anchor million dyadic shared nest distribution sole sole_direct"),
    ("statements", "clauses permutation opinion markers marker_cost"),
    ("display", "hinge elastic retain transfer partners"),
    ("addresses", "pooled addresses orders edition"),
    ("facts", "channels implicit storage missing"),
    ("purchase", "value adaptive_grid champion focus reopen"),
    ("testing", "rivals witness slider continuation survey_time"),
    ("library", "dictionary clock large library clue origin"),
    ("ranking", "survey forum brush grid conserve harmonic precision verification"),
    ("payment", "recovery new_requests frontier invoice radius displacement"),
    (
        "semantics",
        "attention release corrections fragments balance bids admissions race race_field allotment alignment",
    ),
    ("relations", "locate multivalue prior revision lead intent"),
    ("unseen", "silence unfamiliar exits choices cost_unseen cost_known"),
    ("reuse", "prepayment upgrade followup mixed"),
    ("lists", "lab events prices plural"),
    ("articles", "transfer consistency editions occlusion citations"),
    (
        "equations",
        "portable response pins mesh_limit rays bearings compass carriers widths "
        "shelves water vertices last neighbors twins gauge argument",
    ),
    ("completion", "roles influence scatter subjects oracle"),
    ("endmatter", "concise"),
    ("answers", "expansion compression last_source"),
    ("timed", "density half fee long_row"),
    ("measured", "omissions attention_clock retrieved prices edge_mass"),
    ("fresh", "bottleneck partial rapid river drift"),
    ("horizon", "depths disappearing additions charges"),
    ("screens", "surface hidden certificate"),
    ("passages", "changes selection sampling"),
    ("shelves", "judgments trade links extent record"),
    ("quantity", "another intervals crossings"),
    ("spectrum", "normalize audit service"),
    ("choices", "bound pause jury differences tally comparisons schedule depth"),
    ("purchases", "second another threshold edges cuts recheck mixture"),
    ("students", "protect live"),
    ("couriers", "measured margins moving"),
    (
        "prefixes",
        "reader positions angles continuations continuations_real capacity arithmetic groups",
    ),
    ("arrivals", "arrival hidden unknown"),
    ("precision", "mask replay interval stories"),
    ("continuity", "shared price schedule order moment resolution preserve pilot upper single"),
    ("decisions", "signal first forecast resolution clock proof cheaper competitors"),
    (
        "phrases",
        "wording scores width locator field extent missing exchange proposals capacity uncertainty release",
    ),
    ("chapter_views", "purpose retain context competition own curve switches costs verify_point"),
    ("request_time", "blocks arriving early"),
    ("find_evidence", "peak count windows promises marks capped signed locate_early arrived bill"),
    ("long_stories", "write_first more_keys rates charge early ceiling exchange votes verdict"),
    (
        "fast_reader",
        "first_pass faster_open short_tail moving halve_path new_collection new_failures serving full_time new_limit",
    ),
    (
        "choose_words",
        "search_words search_result credit_plans book_outcome view_grid book_clock possibility hindsight matched_work waiting",
    ),
    ("jump", "jump_price price_field address_cost answer_loss large_field"),
    ("early_vote", "accuracy timing packing"),
    ("exact_words", "settled payment approximate"),
    ("later_terms", "two_prices cost_frontier randomize delivery"),
    ("book_cost", "near_words scan position_only writer measured"),
    ("position_field", "cuts kernels projection first costs"),
    ("book_context", "primitive memories paired adaptive charged reuse stage"),
    ("book_detail", "precision layers text_gain prices speed"),
    ("book_precision", "code levels latency end_to_end new_price"),
    ("book_smaller", "training smaller_cost repeated_fit delivery"),
    ("book_planner", "model allocate comparisons resolution integral timing diffusion learned"),
    ("article_budget", "effect freeze finalists transfer difference reuse"),
    ("book_delivery", "readers price threshold resolution remaining"),
    ("zoom_paths", "path design accuracy intervals deep replay"),
    ("context_effect", "context retain distance prices limits"),
    ("predict_context", "forecast copies allocate answers isolate"),
    ("passage_queue", "prepare charges complete choice"),
    ("word_law", "apple equation precision support utility"),
    ("score_words", "peak rival records time"),
    ("send_context", "context trade expense risk"),
    ("last_message", "start effect selector training"),
    ("widths", "sorting sizes packing proof"),
    ("width_clock", "trial budget changed"),
    (
        "endmatter",
        "topics further evidence services prefixes preservation deciding quoting expanding finding story_guide fast_guide seek_guide jump_guide vote_guide cost_guide context_guide planning_guide field_guide reply_guide budget_guide catalog",
    ),
)


def assemble(b):
    for topic, pages in SECTIONS:
        module = import_module("reports." + topic)
        for name in pages.split():
            getattr(module, name)(b)
    fixed = dict(
        index=2,
        opening=3,
        summaries=7,
        service=11,
        allowance=13,
        belief=16,
        actions=19,
        comparison=20,
        notes=21,
        guide=22,
    )
    if any(b.idx[k] != n for k, n in fixed.items()):
        raise ValueError("Check print references on the contents page")


def main():
    stage = OUT.with_suffix(".part")
    b = Book(stage)
    assemble(b)
    b.finish()
    stage.replace(OUT)
    print("Published locally", OUT.name, OUT.stat().st_size)


if __name__ == "__main__":
    main()
