"""Stage 7: Linguistic preset library covering 6 core phenomena."""

from __future__ import annotations

from typing import Any

CATEGORIES = [
    {"id": "coreference", "label": "Coreference"},
    {"id": "negation", "label": "Negation"},
    {"id": "polysemy", "label": "Polysemy"},
    {"id": "syntax", "label": "Syntax"},
    {"id": "long_distance", "label": "Long-Distance Dependencies"},
    {"id": "contextual_meaning", "label": "Contextual Meaning"},
]

PRESETS: list[dict[str, Any]] = [
    # --- Coreference (3) ---
    {
        "id": "coref_dog_cat",
        "category": "coreference",
        "title": "Pronoun: dog vs. cat (excited / tired)",
        "sentences": [
            "The dog chased the cat because it was excited.",
            "The dog chased the cat because it was tired.",
        ],
        "target_word": None,
        "what_to_look_for": (
            "Compare how 'it' attends to 'dog' vs. 'cat' across layers and heads "
            "when the final adjective flips between 'excited' and 'tired'."
        ),
        "suggested_view": "compare",
        "sweep_probes": [
            {
                "label": "excited: 'it' -> 'dog' vs 'cat'",
                "sentence_index": 0,
                "query_token": "it",
                "target_tokens": ["dog", "cat"],
            },
            {
                "label": "tired: 'it' -> 'dog' vs 'cat'",
                "sentence_index": 1,
                "query_token": "it",
                "target_tokens": ["dog", "cat"],
            },
        ],
    },
    {
        "id": "coref_trophy_suitcase",
        "category": "coreference",
        "title": "Winograd schema: trophy / suitcase (big / small)",
        "sentences": [
            "The trophy didn't fit in the suitcase because it was too big.",
            "The trophy didn't fit in the suitcase because it was too small.",
        ],
        "target_word": None,
        "what_to_look_for": (
            "Check whether 'it' shifts attention between 'trophy' and 'suitcase' "
            "when 'big' changes to 'small' in this classic Winograd pair."
        ),
        "suggested_view": "compare",
        "sweep_probes": [
            {
                "label": "too big: 'it' -> 'trophy' vs 'suitcase'",
                "sentence_index": 0,
                "query_token": "it",
                "target_tokens": ["trophy", "suitcase"],
            },
            {
                "label": "too small: 'it' -> 'trophy' vs 'suitcase'",
                "sentence_index": 1,
                "query_token": "it",
                "target_tokens": ["trophy", "suitcase"],
            },
        ],
    },
    {
        "id": "coref_maria_anna",
        "category": "coreference",
        "title": "Ambiguous pronoun: Maria told Anna that she won",
        "sentences": ["Maria told Anna that she won."],
        "target_word": None,
        "what_to_look_for": (
            "Inspect which heads link 'she' back to 'maria' vs. 'anna' when the "
            "context leaves the antecedent ambiguous."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'she' -> 'maria' vs 'anna'",
                "sentence_index": 0,
                "query_token": "she",
                "target_tokens": ["maria", "anna"],
            }
        ],
    },
    # --- Negation (3) ---
    {
        "id": "neg_movie_good",
        "category": "negation",
        "title": "Polarity flip: The movie was (not) good",
        "sentences": [
            "The movie was good.",
            "The movie was not good.",
        ],
        "target_word": None,
        "what_to_look_for": (
            "Notice how inserting 'not' pulls attention from 'good' and 'was' "
            "onto the negation token."
        ),
        "suggested_view": "compare",
        "sweep_probes": [
            {
                "label": "positive: 'good' -> 'was' vs 'movie'",
                "sentence_index": 0,
                "query_token": "good",
                "target_tokens": ["was", "movie"],
            },
            {
                "label": "negated: 'good' -> 'not' vs 'was'",
                "sentence_index": 1,
                "query_token": "good",
                "target_tokens": ["not", "was"],
            },
        ],
    },
    {
        "id": "neg_like_it",
        "category": "negation",
        "title": "Contracted negation: I like it vs. I don't like it",
        "sentences": [
            "I like it.",
            "I don't like it.",
        ],
        "target_word": None,
        "what_to_look_for": (
            "Observe how WordPiece splits 'don't' into 'don', \"'\", 't' and how "
            "'like' distributes attention across those sub-tokens."
        ),
        "suggested_view": "compare",
        "sweep_probes": [
            {
                "label": "affirmative: 'like' -> 'i' vs 'it'",
                "sentence_index": 0,
                "query_token": "like",
                "target_tokens": ["i", "it"],
            },
            {
                "label": "negated: 'like' -> 'don' vs 'it'",
                "sentence_index": 1,
                "query_token": "like",
                "target_tokens": ["don", "it"],
            },
        ],
    },
    {
        "id": "neg_no_one_came",
        "category": "negation",
        "title": "Negative quantifier: No one came",
        "sentences": ["No one came."],
        "target_word": None,
        "what_to_look_for": (
            "Look at how 'came' and 'one' interact with the negative quantifier 'no'."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'came' -> 'no' vs 'one'",
                "sentence_index": 0,
                "query_token": "came",
                "target_tokens": ["no", "one"],
            }
        ],
    },
    # --- Polysemy (4) ---
    {
        "id": "poly_bank_embeddings",
        "category": "polysemy",
        "title": 'Polysemy: "bank" across 4 contexts',
        "sentences": [
            "I sat on the river bank watching the water.",
            "She deposited cash at the local bank.",
            "He donated at the blood bank downtown.",
            "The plane began to bank sharply left.",
        ],
        "target_word": "bank",
        "what_to_look_for": (
            "Watch the money/blood senses stay closer to each other than to "
            "'river bank' or the verb 'to bank' in deeper encoder layers."
        ),
        "suggested_view": "embeddings",
    },
    {
        "id": "poly_bat_embeddings",
        "category": "polysemy",
        "title": 'Polysemy: "bat" (baseball vs. animal)',
        "sentences": [
            "He swung the wooden bat at the fastball.",
            "A nocturnal bat flew out of the cave.",
        ],
        "target_word": "bat",
        "what_to_look_for": (
            "See how 'bat' starts near 1.0 similarity at Layer 0 (same input token) "
            "and diverges sharply across higher layers."
        ),
        "suggested_view": "embeddings",
    },
    {
        "id": "poly_light_embeddings",
        "category": "polysemy",
        "title": 'Polysemy: "light" (weight vs. brightness)',
        "sentences": [
            "This empty cardboard box is very light.",
            "Turn on the overhead light in the kitchen.",
        ],
        "target_word": "light",
        "what_to_look_for": (
            "Track how the adjective ('not heavy') and noun ('lamp') senses "
            "separate in contextual layers 4–12."
        ),
        "suggested_view": "embeddings",
    },
    {
        "id": "poly_bat_compare",
        "category": "polysemy",
        "title": "Attention contrast: She saw a bat vs. He swung the bat",
        "sentences": [
            "She saw a bat.",
            "He swung the bat.",
        ],
        "target_word": None,
        "what_to_look_for": (
            "Compare which verb/determiner context tokens 'bat' attends to in "
            "animal vs. sports contexts."
        ),
        "suggested_view": "compare",
        "sweep_probes": [
            {
                "label": "saw: 'bat' -> 'saw' vs 'she'",
                "sentence_index": 0,
                "query_token": "bat",
                "target_tokens": ["saw", "she"],
            },
            {
                "label": "swung: 'bat' -> 'swung' vs 'he'",
                "sentence_index": 1,
                "query_token": "bat",
                "target_tokens": ["swung", "he"],
            },
        ],
    },
    # --- Syntax (3) ---
    {
        "id": "syn_subject_verb_distractor",
        "category": "syntax",
        "title": "Subject-verb agreement: The keys to the cabinet are...",
        "sentences": ["The keys to the cabinet are on the table."],
        "target_word": None,
        "what_to_look_for": (
            "Check whether plural verb 'are' attends more strongly to the true "
            "head noun 'keys' or the closer distractor 'cabinet'."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'are' -> 'keys' vs 'cabinet'",
                "sentence_index": 0,
                "query_token": "are",
                "target_tokens": ["keys", "cabinet"],
            }
        ],
    },
    {
        "id": "syn_adj_noun",
        "category": "syntax",
        "title": "Adjective-noun modifier: The red ball rolled quickly",
        "sentences": ["The red ball rolled quickly."],
        "target_word": None,
        "what_to_look_for": (
            "Look for local syntactic heads linking 'red' to 'ball' and 'quickly' "
            "to 'rolled'."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'red' -> 'ball' vs 'rolled'",
                "sentence_index": 0,
                "query_token": "red",
                "target_tokens": ["ball", "rolled"],
            }
        ],
    },
    {
        "id": "syn_verb_object",
        "category": "syntax",
        "title": "Verb-object pair: The chef prepared a delicious meal",
        "sentences": ["The chef prepared a delicious meal."],
        "target_word": None,
        "what_to_look_for": (
            "Find heads where the direct object 'meal' or verb 'prepared' links "
            "across the modifier 'delicious'."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'meal' -> 'prepared' vs 'delicious'",
                "sentence_index": 0,
                "query_token": "meal",
                "target_tokens": ["prepared", "delicious"],
            }
        ],
    },
    # --- Long-Distance Dependencies (3) ---
    {
        "id": "long_book_author_prize",
        "category": "long_distance",
        "title": "Nested relative clause: The book that the author...",
        "sentences": ["The book that the author who won the prize wrote was long."],
        "target_word": None,
        "what_to_look_for": (
            "Look for heads connecting 'wrote' back to 'book'/'author' and 'was' "
            "back to 'book' across the embedded clause."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'was' -> 'book' vs 'prize'",
                "sentence_index": 0,
                "query_token": "was",
                "target_tokens": ["book", "prize"],
            },
            {
                "label": "'wrote' -> 'author' vs 'book'",
                "sentence_index": 0,
                "query_token": "wrote",
                "target_tokens": ["author", "book"],
            },
        ],
    },
    {
        "id": "long_violin_orchestra",
        "category": "long_distance",
        "title": "Relative clause: The violin that the musician...",
        "sentences": [
            "The violin that the musician from the orchestra played sounded warm."
        ],
        "target_word": None,
        "what_to_look_for": (
            "Track whether 'sounded' attends back to 'violin' rather than the "
            "intervening nouns 'musician' and 'orchestra'."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'sounded' -> 'violin' vs 'orchestra'",
                "sentence_index": 0,
                "query_token": "sounded",
                "target_tokens": ["violin", "orchestra"],
            }
        ],
    },
    {
        "id": "long_students_semester",
        "category": "long_distance",
        "title": "Long subject clause: The students who studied...",
        "sentences": ["The students who studied all semester passed easily."],
        "target_word": None,
        "what_to_look_for": (
            "Inspect whether the main verb 'passed' links back to 'students' over "
            "the relative clause."
        ),
        "suggested_view": "single",
        "sweep_probes": [
            {
                "label": "'passed' -> 'students' vs 'semester'",
                "sentence_index": 0,
                "query_token": "passed",
                "target_tokens": ["students", "semester"],
            }
        ],
    },
    # --- Contextual Meaning (3) ---
    {
        "id": "ctx_play_embeddings",
        "category": "contextual_meaning",
        "title": 'Contextual meaning: "play" (theater vs. sports)',
        "sentences": [
            "We watched a gripping play at the theater.",
            "The quarterback called a risky play.",
            "Actors rehearsed the final play before opening night.",
        ],
        "target_word": "play",
        "what_to_look_for": (
            "Compare how the two theater sentences cluster together vs. the "
            "football sense of 'play' in the similarity matrix and PCA plot."
        ),
        "suggested_view": "embeddings",
    },
    {
        "id": "ctx_cold_embeddings",
        "category": "contextual_meaning",
        "title": 'Contextual meaning: "cold" (temperature vs. illness)',
        "sentences": [
            "She ordered a cold drink at the cafe.",
            "He caught a terrible cold last week.",
            "An icy cold wind blew across the lake.",
        ],
        "target_word": "cold",
        "what_to_look_for": (
            "See whether temperature uses ('cold drink', 'cold wind') stay closer "
            "to each other than to the noun 'a terrible cold'."
        ),
        "suggested_view": "embeddings",
    },
    {
        "id": "ctx_play_compare",
        "category": "contextual_meaning",
        "title": 'Attention contrast: "play" in theater vs. football',
        "sentences": [
            "We watched a gripping play at the theater.",
            "The quarterback called a risky play.",
        ],
        "target_word": None,
        "what_to_look_for": (
            "Compare which context cues ('theater'/'watched' vs. "
            "'quarterback'/'called') 'play' attends to in each sentence."
        ),
        "suggested_view": "compare",
        "sweep_probes": [
            {
                "label": "theater: 'play' -> 'theater' vs 'watched'",
                "sentence_index": 0,
                "query_token": "play",
                "target_tokens": ["theater", "watched"],
            },
            {
                "label": "sports: 'play' -> 'quarterback' vs 'called'",
                "sentence_index": 1,
                "query_token": "play",
                "target_tokens": ["quarterback", "called"],
            },
        ],
    },
]
