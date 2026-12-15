# Raw Phenomena Study Measurements (`bert-base-uncased`)

- **Generated at:** 2026-12-15T08:28:18.679331+00:00
- **Normalization:** `[CLS]` and `[SEP]` excluded per row; remaining key weights renormalized to sum to `1.0`.
- **Baseline:** Mean and population standard deviation across all `144` (`12 × 12`) heads.

## 1. Head Sweep Summary

| Category | Preset | Probe | Target 1 (mean ± std, top head) | Target 2 (mean ± std, top head) | Winner (Mean / Peak) |
| --- | --- | --- | --- | --- | --- |
| coreference | `coref_dog_cat` | excited: 'it' -> 'dog' vs 'cat' | `dog`: 0.0865 ± 0.1289 (L8H10=0.7701) | `cat`: 0.0805 ± 0.1057 (L6H4=0.6532) | `dog` / `dog` |
| coreference | `coref_dog_cat` | tired: 'it' -> 'dog' vs 'cat' | `dog`: 0.0891 ± 0.1293 (L8H10=0.7145) | `cat`: 0.0897 ± 0.1178 (L6H4=0.6892) | `cat` / `dog` |
| coreference | `coref_trophy_suitcase` | too big: 'it' -> 'trophy' vs 'suitcase' | `trophy`: 0.0829 ± 0.1258 (L3H10=0.8233) | `suitcase`: 0.0646 ± 0.0746 (L6H4=0.4320) | `trophy` / `trophy` |
| coreference | `coref_trophy_suitcase` | too small: 'it' -> 'trophy' vs 'suitcase' | `trophy`: 0.0815 ± 0.1243 (L3H10=0.8535) | `suitcase`: 0.0667 ± 0.0807 (L6H4=0.4856) | `trophy` / `trophy` |
| coreference | `coref_maria_anna` | 'she' -> 'maria' vs 'anna' | `maria`: 0.0995 ± 0.1501 (L8H10=0.8937) | `anna`: 0.1014 ± 0.1423 (L8H0=0.7423) | `anna` / `maria` |
| negation | `neg_movie_good` | positive: 'good' -> 'was' vs 'movie' | `was`: 0.1970 ± 0.2156 (L3H5=0.9807) | `movie`: 0.1585 ± 0.1855 (L3H10=0.9463) | `was` / `was` |
| negation | `neg_movie_good` | negated: 'good' -> 'not' vs 'was' | `not`: 0.1667 ± 0.2026 (L3H5=0.9637) | `was`: 0.1130 ± 0.1058 (L2H1=0.6781) | `not` / `not` |
| negation | `neg_like_it` | affirmative: 'like' -> 'i' vs 'it' | `i`: 0.2329 ± 0.2622 (L3H5=0.9950) | `it`: 0.2587 ± 0.2395 (L2H0=1.0000) | `it` / `it` |
| negation | `neg_like_it` | negated: 'like' -> 'don' vs 'it' | `don`: 0.0957 ± 0.1082 (L7H4=0.6447) | `it`: 0.1992 ± 0.2361 (L2H9=1.0000) | `it` / `it` |
| negation | `neg_no_one_came` | 'came' -> 'no' vs 'one' | `no`: 0.1831 ± 0.1442 (L1H10=0.8146) | `one`: 0.2173 ± 0.1841 (L1H4=0.8383) | `one` / `one` |
| polysemy | `poly_bat_compare` | saw: 'bat' -> 'saw' vs 'she' | `saw`: 0.1703 ± 0.1487 (L6H9=0.7072) | `she`: 0.1054 ± 0.1107 (L11H0=0.5027) | `saw` / `saw` |
| polysemy | `poly_bat_compare` | swung: 'bat' -> 'swung' vs 'he' | `swung`: 0.2045 ± 0.1937 (L6H10=0.8202) | `he`: 0.1131 ± 0.1258 (L8H4=0.6509) | `swung` / `swung` |
| syntax | `syn_subject_verb_distractor` | 'are' -> 'keys' vs 'cabinet' | `keys`: 0.0940 ± 0.1381 (L3H10=0.8451) | `cabinet`: 0.0680 ± 0.1178 (L3H5=0.9284) | `keys` / `cabinet` |
| syntax | `syn_adj_noun` | 'red' -> 'ball' vs 'rolled' | `ball`: 0.2221 ± 0.2409 (L2H0=1.0000) | `rolled`: 0.1182 ± 0.1142 (L5H11=0.6033) | `ball` / `ball` |
| syntax | `syn_verb_object` | 'meal' -> 'prepared' vs 'delicious' | `prepared`: 0.1401 ± 0.1335 (L6H10=0.8074) | `delicious`: 0.1468 ± 0.1677 (L6H11=0.9339) | `delicious` / `delicious` |
| long_distance | `long_book_author_prize` | 'was' -> 'book' vs 'prize' | `book`: 0.0621 ± 0.0833 (L9H1=0.4325) | `prize`: 0.0342 ± 0.0482 (L0H1=0.2572) | `book` / `book` |
| long_distance | `long_book_author_prize` | 'wrote' -> 'author' vs 'book' | `author`: 0.0578 ± 0.0817 (L7H4=0.5532) | `book`: 0.1060 ± 0.1574 (L7H10=0.9023) | `book` / `book` |
| long_distance | `long_violin_orchestra` | 'sounded' -> 'violin' vs 'orchestra' | `violin`: 0.0613 ± 0.0879 (L0H1=0.4616) | `orchestra`: 0.0440 ± 0.0650 (L0H3=0.3829) | `violin` / `violin` |
| long_distance | `long_students_semester` | 'passed' -> 'students' vs 'semester' | `students`: 0.0682 ± 0.0886 (L8H10=0.4630) | `semester`: 0.1051 ± 0.1663 (L3H5=0.9153) | `semester` / `semester` |
| contextual_meaning | `ctx_play_compare` | theater: 'play' -> 'theater' vs 'watched' | `theater`: 0.1053 ± 0.1474 (L0H11=0.9320) | `watched`: 0.1109 ± 0.1550 (L6H10=0.8380) | `watched` / `theater` |
| contextual_meaning | `ctx_play_compare` | sports: 'play' -> 'quarterback' vs 'called' | `quarterback`: 0.1215 ± 0.1797 (L2H10=0.9670) | `called`: 0.1451 ± 0.1580 (L6H10=0.8828) | `called` / `quarterback` |

## 2. Top-5 Heads per Sweep Probe

### `coref_dog_cat` — excited: 'it' -> 'dog' vs 'cat'
Sentence: `The dog chased the cat because it was excited.` (query: `it`)
- Target `dog` (mean=0.0865, std=0.1289): L8H10=0.7701, L10H6=0.6957, L3H10=0.6378, L6H2=0.4967, L9H1=0.3670
- Target `cat` (mean=0.0805, std=0.1057): L6H4=0.6532, L9H0=0.4885, L2H10=0.4875, L9H8=0.3595, L4H10=0.3584

### `coref_dog_cat` — tired: 'it' -> 'dog' vs 'cat'
Sentence: `The dog chased the cat because it was tired.` (query: `it`)
- Target `dog` (mean=0.0891, std=0.1293): L8H10=0.7145, L10H6=0.6823, L3H10=0.6647, L6H2=0.5443, L9H1=0.3580
- Target `cat` (mean=0.0897, std=0.1178): L6H4=0.6892, L9H0=0.5669, L2H10=0.4712, L10H1=0.4062, L9H8=0.3949

### `coref_trophy_suitcase` — too big: 'it' -> 'trophy' vs 'suitcase'
Sentence: `The trophy didn't fit in the suitcase because it was too big.` (query: `it`)
- Target `trophy` (mean=0.0829, std=0.1258): L3H10=0.8233, L8H10=0.7030, L9H7=0.5247, L6H4=0.3822, L4H3=0.3362
- Target `suitcase` (mean=0.0646, std=0.0746): L6H4=0.4320, L9H5=0.3024, L4H10=0.2909, L9H7=0.2745, L2H10=0.2677

### `coref_trophy_suitcase` — too small: 'it' -> 'trophy' vs 'suitcase'
Sentence: `The trophy didn't fit in the suitcase because it was too small.` (query: `it`)
- Target `trophy` (mean=0.0815, std=0.1243): L3H10=0.8535, L8H10=0.6739, L9H7=0.5146, L8H5=0.3842, L4H3=0.3760
- Target `suitcase` (mean=0.0667, std=0.0807): L6H4=0.4856, L4H10=0.3670, L9H7=0.3229, L2H10=0.2824, L9H5=0.2648

### `coref_maria_anna` — 'she' -> 'maria' vs 'anna'
Sentence: `Maria told Anna that she won.` (query: `she`)
- Target `maria` (mean=0.0995, std=0.1501): L8H10=0.8937, L6H2=0.7808, L9H1=0.7360, L1H11=0.5854, L9H10=0.5314
- Target `anna` (mean=0.1014, std=0.1423): L8H0=0.7423, L3H10=0.6838, L0H3=0.6827, L2H8=0.6154, L9H2=0.5779

### `neg_movie_good` — positive: 'good' -> 'was' vs 'movie'
Sentence: `The movie was good.` (query: `good`)
- Target `was` (mean=0.1970, std=0.2156): L3H5=0.9807, L1H4=0.9765, L7H4=0.9384, L6H11=0.9247, L2H1=0.8609
- Target `movie` (mean=0.1585, std=0.1855): L3H10=0.9463, L4H10=0.6990, L7H10=0.6738, L6H7=0.6447, L9H7=0.6270

### `neg_movie_good` — negated: 'good' -> 'not' vs 'was'
Sentence: `The movie was not good.` (query: `good`)
- Target `not` (mean=0.1667, std=0.2026): L3H5=0.9637, L6H11=0.9198, L7H3=0.8036, L6H2=0.7987, L7H4=0.7882
- Target `was` (mean=0.1130, std=0.1058): L2H1=0.6781, L6H9=0.4330, L5H6=0.3917, L8H6=0.3748, L3H4=0.3728

### `neg_like_it` — affirmative: 'like' -> 'i' vs 'it'
Sentence: `I like it.` (query: `like`)
- Target `i` (mean=0.2329, std=0.2622): L3H5=0.9950, L6H11=0.9935, L7H4=0.9799, L0H2=0.9716, L0H3=0.9235
- Target `it` (mean=0.2587, std=0.2395): L2H0=1.0000, L2H9=1.0000, L5H9=0.9918, L3H9=0.9799, L4H11=0.9675

### `neg_like_it` — negated: 'like' -> 'don' vs 'it'
Sentence: `I don't like it.` (query: `like`)
- Target `don` (mean=0.0957, std=0.1082): L7H4=0.6447, L3H11=0.4717, L1H10=0.4402, L0H3=0.4260, L4H6=0.3864
- Target `it` (mean=0.1992, std=0.2361): L2H9=1.0000, L2H0=0.9999, L5H9=0.9955, L4H11=0.9751, L1H1=0.9736

### `neg_no_one_came` — 'came' -> 'no' vs 'one'
Sentence: `No one came.` (query: `came`)
- Target `no` (mean=0.1831, std=0.1442): L1H10=0.8146, L5H10=0.7235, L3H11=0.6409, L8H9=0.5158, L6H9=0.4991
- Target `one` (mean=0.2173, std=0.1841): L1H4=0.8383, L5H1=0.8233, L6H11=0.7673, L0H2=0.7334, L3H5=0.6887

### `poly_bat_compare` — saw: 'bat' -> 'saw' vs 'she'
Sentence: `She saw a bat.` (query: `bat`)
- Target `saw` (mean=0.1703, std=0.1487): L6H9=0.7072, L3H11=0.6511, L6H10=0.6445, L3H10=0.5138, L9H4=0.5012
- Target `she` (mean=0.1054, std=0.1107): L11H0=0.5027, L1H3=0.5002, L1H2=0.4870, L10H11=0.4831, L0H0=0.4510

### `poly_bat_compare` — swung: 'bat' -> 'swung' vs 'he'
Sentence: `He swung the bat.` (query: `bat`)
- Target `swung` (mean=0.2045, std=0.1937): L6H10=0.8202, L6H9=0.7802, L6H5=0.7365, L3H8=0.6901, L2H10=0.6549
- Target `he` (mean=0.1131, std=0.1258): L8H4=0.6509, L8H10=0.5301, L6H1=0.5282, L8H11=0.4912, L9H1=0.4839

### `syn_subject_verb_distractor` — 'are' -> 'keys' vs 'cabinet'
Sentence: `The keys to the cabinet are on the table.` (query: `are`)
- Target `keys` (mean=0.0940, std=0.1381): L3H10=0.8451, L7H4=0.6733, L6H10=0.6402, L4H10=0.6385, L6H1=0.5212
- Target `cabinet` (mean=0.0680, std=0.1178): L3H5=0.9284, L6H11=0.7025, L1H4=0.3846, L0H2=0.3619, L6H9=0.3614

### `syn_adj_noun` — 'red' -> 'ball' vs 'rolled'
Sentence: `The red ball rolled quickly.` (query: `red`)
- Target `ball` (mean=0.2221, std=0.2409): L2H0=1.0000, L2H9=1.0000, L5H9=0.9882, L3H9=0.9795, L4H11=0.9549
- Target `rolled` (mean=0.1182, std=0.1142): L5H11=0.6033, L7H1=0.5720, L6H5=0.4689, L0H5=0.4525, L8H9=0.4414

### `syn_verb_object` — 'meal' -> 'prepared' vs 'delicious'
Sentence: `The chef prepared a delicious meal.` (query: `meal`)
- Target `prepared` (mean=0.1401, std=0.1335): L6H10=0.8074, L6H3=0.6814, L6H9=0.5517, L3H8=0.4952, L7H9=0.4837
- Target `delicious` (mean=0.1468, std=0.1677): L6H11=0.9339, L0H2=0.8440, L3H5=0.7303, L7H4=0.5997, L0H11=0.5973

### `long_book_author_prize` — 'was' -> 'book' vs 'prize'
Sentence: `The book that the author who won the prize wrote was long.` (query: `was`)
- Target `book` (mean=0.0621, std=0.0833): L9H1=0.4325, L6H10=0.4040, L7H10=0.3998, L7H4=0.3418, L6H0=0.2929
- Target `prize` (mean=0.0342, std=0.0482): L0H1=0.2572, L1H2=0.2404, L8H1=0.2162, L3H11=0.1968, L9H11=0.1741

### `long_book_author_prize` — 'wrote' -> 'author' vs 'book'
Sentence: `The book that the author who won the prize wrote was long.` (query: `wrote`)
- Target `author` (mean=0.0578, std=0.0817): L7H4=0.5532, L0H9=0.3755, L8H10=0.3013, L0H6=0.2830, L9H9=0.2621
- Target `book` (mean=0.1060, std=0.1574): L7H10=0.9023, L6H5=0.7449, L3H10=0.7041, L5H7=0.6186, L10H10=0.5324

### `long_violin_orchestra` — 'sounded' -> 'violin' vs 'orchestra'
Sentence: `The violin that the musician from the orchestra played sounded warm.` (query: `sounded`)
- Target `violin` (mean=0.0613, std=0.0879): L0H1=0.4616, L8H10=0.4443, L3H10=0.4378, L7H4=0.3300, L0H9=0.3162
- Target `orchestra` (mean=0.0440, std=0.0650): L0H3=0.3829, L0H6=0.2932, L0H11=0.2872, L2H10=0.2757, L0H1=0.2494

### `long_students_semester` — 'passed' -> 'students' vs 'semester'
Sentence: `The students who studied all semester passed easily.` (query: `passed`)
- Target `students` (mean=0.0682, std=0.0886): L8H10=0.4630, L4H10=0.3929, L7H4=0.3851, L7H11=0.3719, L5H3=0.3305
- Target `semester` (mean=0.1051, std=0.1663): L3H5=0.9153, L3H10=0.8100, L4H7=0.7825, L0H2=0.7774, L1H4=0.7739

### `ctx_play_compare` — theater: 'play' -> 'theater' vs 'watched'
Sentence: `We watched a gripping play at the theater.` (query: `play`)
- Target `theater` (mean=0.1053, std=0.1474): L0H11=0.9320, L2H10=0.7970, L0H5=0.6025, L0H1=0.5981, L0H8=0.4717
- Target `watched` (mean=0.1109, std=0.1550): L6H10=0.8380, L0H3=0.7678, L4H6=0.7357, L6H3=0.6432, L5H6=0.5232

### `ctx_play_compare` — sports: 'play' -> 'quarterback' vs 'called'
Sentence: `The quarterback called a risky play.` (query: `play`)
- Target `quarterback` (mean=0.1215, std=0.1797): L2H10=0.9670, L0H11=0.8231, L9H7=0.8051, L0H5=0.7009, L4H0=0.6740
- Target `called` (mean=0.1451, std=0.1580): L6H10=0.8828, L7H9=0.6589, L6H9=0.5980, L7H3=0.5850, L3H11=0.5639

## 3. Contextual Embedding Cosine Similarity (Layer 0 vs. Layer 6 vs. Layer 12)

| Preset | Target Word | Pair | Layer 0 | Layer 6 | Layer 12 |
| --- | --- | --- | --- | --- | --- |
| `poly_bank_embeddings` | `bank` | S1 vs S2 | 0.9713 | 0.5345 | 0.4922 |
| `poly_bank_embeddings` | `bank` | S1 vs S3 | 1.0000 | 0.5446 | 0.4913 |
| `poly_bank_embeddings` | `bank` | S1 vs S4 | 0.9725 | 0.5393 | 0.4079 |
| `poly_bank_embeddings` | `bank` | S2 vs S3 | 0.9713 | 0.7518 | 0.7103 |
| `poly_bank_embeddings` | `bank` | S2 vs S4 | 0.9542 | 0.4642 | 0.3383 |
| `poly_bank_embeddings` | `bank` | S3 vs S4 | 0.9725 | 0.4754 | 0.3431 |
| `poly_bat_embeddings` | `bat` | S1 vs S2 | 0.9593 | 0.6305 | 0.4963 |
| `poly_light_embeddings` | `light` | S1 vs S2 | 0.9489 | 0.5945 | 0.4528 |
| `ctx_play_embeddings` | `play` | S1 vs S2 | 0.9705 | 0.6182 | 0.4635 |
| `ctx_play_embeddings` | `play` | S1 vs S3 | 0.9505 | 0.7771 | 0.8309 |
| `ctx_play_embeddings` | `play` | S2 vs S3 | 0.9689 | 0.5742 | 0.4664 |
| `ctx_cold_embeddings` | `cold` | S1 vs S2 | 0.9661 | 0.6873 | 0.5445 |
| `ctx_cold_embeddings` | `cold` | S1 vs S3 | 0.9662 | 0.7387 | 0.6751 |
| `ctx_cold_embeddings` | `cold` | S2 vs S3 | 0.9472 | 0.6707 | 0.6020 |
