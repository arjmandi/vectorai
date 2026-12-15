"""Fictional articles for an offline, no-training-data reader. Each row is an independent edition."""

CASES = (
    (
        "present",
        "Blue Orchard",
        (
            "Blue Orchard is a 2024 drama film directed by Nira Vale.",
            "The story follows a young violin maker in a coastal town.",
        ),
        "director",
        (0, "Nira Vale", 1),
    ),
    (
        "revised",
        "Blue Orchard",
        (
            "Blue Orchard is a 2024 drama film directed by Tomi Ren.",
            "The story follows a young violin maker in a coastal town.",
        ),
        "director",
        (0, "Tomi Ren", 1),
    ),
    (
        "missing",
        "Western Harbor",
        ("Western Harbor is a short film written by Nira Vale.", "Tomi Ren designed the costumes."),
        "director",
        None,
    ),
    (
        "negative",
        "Arrow Lake",
        (
            "Arrow Lake was not directed by Nira Vale.",
            "The film premiered at an outdoor screening.",
        ),
        "director",
        None,
    ),
    (
        "later correction",
        "Moon Cable",
        (
            "Moon Cable is a documentary film directed by Nira Vale.",
            "Correction: the first sentence is wrong. Tomi Ren directed the film.",
        ),
        "director",
        (1, "Tomi Ren", 1),
    ),
    (
        "repeated",
        "Dune Station",
        (
            "Dune Station was produced by Nira Vale and directed by Nira Vale.",
            "The cast includes Tomi Ren.",
        ),
        "director",
        (0, "Nira Vale", 2),
    ),
    (
        "multiple",
        "Open Sky",
        ("Open Sky is an animated film directed by Tomi Ren and Nira Vale.",),
        "director",
        ((0, "Tomi Ren", 1), (0, "Nira Vale", 1)),
    ),
    (
        "other role",
        "Pocket Sundial",
        ("Pocket Sundial was directed by Tomi Ren.", "The film was produced by Nira Vale."),
        "producer",
        (1, "Nira Vale", 1),
    ),
    (
        "reported speech",
        "Hidden Bells",
        ("The rumor that Hidden Bells was directed by Tomi Ren is false.",),
        "director",
        None,
    ),
    (
        "surname twice",
        "Little Bridge",
        (
            "Little Bridge is a short film directed by Sari Nox.",
            "The score was written by Johan Nox.",
        ),
        "composer",
        (1, "Johan Nox", 1),
    ),
    (
        "name variant",
        "Winter Market",
        ("Winter Market is a musical film directed by Ido Van Rell.",),
        "director",
        (0, "Ido Van Rell", 1),
    ),
    (
        "ambiguous",
        "Three Stations",
        ("Three Stations was directed by Nira Vale.", "Three Stations was directed by Tomi Ren."),
        "director",
        None,
    ),
    (
        "other object",
        "Quiet Work",
        ("The sequel to Quiet Work was directed by Nira Vale.",),
        "director",
        None,
    ),
    (
        "unfamiliar",
        "Rain Day",
        ("Ido Van Rell took the director's chair for Rain Day.",),
        "director",
        (0, "Ido Van Rell", 1),
    ),
    (
        "no text",
        "Missing Reel",
        ("",),
        "director",
        None,
    ),
    (
        "period",
        "River Glass",
        ("River Glass was directed by Ève Monet.",),
        "director",
        (0, "Ève Monet", 1),
    ),
)
