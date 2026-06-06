# Nandi / Kalenjin Language Rules

These notes summarize practical language rules from *A Dictionary of the Nandi
Language*. Use them when preparing, generating, validating, or judging Kalenjin
/ Nandi synthetic text. The source focuses on Nandi, one Kalenjin language, so
rules should be treated as Nandi-specific unless a dataset row clearly belongs
to another Kalenjin variety.

## Language Scope

- Nandi is part of the wider Kalenjin language group.
- Related Kalenjin varieties include Kipsigis, Elgeyo/Keiyo, Tugen, Marakwet,
  Pokot, Sabaot/Sebei, Terik, and others.
- Orthography is not fully standardized across Kalenjin varieties.
- Do not assume every Nandi spelling or form is valid for all Kalenjin dialects.

## Orthography

- Conventional Nandi writing is approximate and loses important phonological
  distinctions.
- The conventional alphabet uses five vowel letters, but Nandi has more vowel
  contrasts than those five letters show.
- Avoid "correcting" Kalenjin text aggressively. Multiple spellings may reflect
  dialect, local practice, or missing tone/ATR notation.
- Preserve apostrophes in forms such as `ng'` when present.
- Preserve doubled vowels when they appear in source text; they may signal a
  meaningful vowel-length contrast in headword spelling.

## Vowels

- Nandi has ten vowel qualities in the phonological analysis:
  five advanced tongue root vowels and five retracted tongue root vowels.
- Conventional writing often does not mark the advanced/retracted tongue root
  distinction.
- The dictionary's phonological transcription marks retracted tongue root with
  an underscore before the word or form.
- Vowel length is contrastive: short and long vowels can distinguish meanings.
- Long vowels are represented phonologically with a colon after the vowel, such
  as `a:`, `e:`, `i:`, `o:`, or `u:`.
- In ordinary text, vowel length may be shown by doubled vowel letters, but this
  is not always consistent.

## Tone

- Nandi has four tone categories:
  high, high-falling, low-falling, and low.
- Tone is meaning-bearing and can distinguish otherwise identical spellings.
- Conventional writing usually does not mark tone.
- Tone may change depending on following words or suffixes.
- Because tone is often absent from dataset text, do not reject a sentence only
  because tone is unmarked.

## Consonants

- Nandi does not make a strong functional distinction between voiced and
  voiceless stop consonants in the same way English does.
- Pairs such as `p/b`, `t/d`, `ch/j`, and `k/g` may alternate depending on
  phonological context.
- For generation, preserve the source spelling rather than normalizing these
  pairs blindly.
- In conventional spelling:
  - `ng'` represents a velar nasal.
  - `ny` represents a palatal nasal.
  - `ch` represents a palatal stop/affricate-like consonant.
- In phonological transcription, the dictionary uses `ng`, `ny`, and `c` for
  these sounds.

## K / G Spelling Tendencies

- `k` tends to be written word-initially, word-finally, before consonants, and
  after `l`, `m`, `n`, or `r`.
- `g` tends to be written between vowels, after consonants other than `l`, `m`,
  `n`, or `r`, and before `i` when `i` represents a semivowel-like sound.
- This is an orthographic convention, not a simple English-style voicing rule.

## P / B Spelling Tendencies

- `b` tends to be written word-initially, word-finally, between vowels, after
  consonants, and before `w`.
- `p` tends to be written before consonants other than `w`.
- Preserve source spelling in dataset rows.

## CH / J Spelling Tendencies

- `ch` is generally used word-initially, except in some girls' names.
- `j` may appear initially in girls' names.
- `ch` tends to be used word-finally, between vowels, and before consonants.
- `j` may occur after `l`, `m`, `n`, `ng'`, or `r`.

## T / D Spelling Tendencies

- `t` is generally used except after `l`, `m`, or `n`.
- `d` tends to be used after `l`, `m`, or `n`.

## Y and I

- Some diphthongs or consonant-plus-y sequences are commonly written with `i`
  in ordinary headwords.
- A strong `y` sound may be written as `iy` in main entries and as `yy` in
  phonological transcription.
- Do not automatically rewrite `i` to `y` or `y` to `i`; rely on source form.

## Nouns

- Nouns may appear in primary and secondary forms.
- Many singular secondary noun forms end with a suffix.
- The form without the suffix can express a more general meaning.
- Plural forms may use different formatives; many words can have more than one
  plural, with meanings or connotations that are not always fully understood.
- Some nouns, especially mass nouns and collectives, normally occur in plural
  form.
- Some nouns do not normally have a plural.

## Gender Prefixes

- `kip-` is commonly associated with male gender.
- `chep-` is commonly associated with female gender.
- Some stems can combine with either prefix; others occur only with one.
- For ethnic/language names, forms may refer to the people, the place, or the
  language depending on context.

## Case and Noun Tone

- Nouns have tonally distinct nominative and accusative forms.
- The nominative form is generally restricted to post-verbal subjects.
- The accusative form is used elsewhere and is the usual citation/reference
  tone unless otherwise marked.
- Because ordinary orthography often lacks tone marks, case distinctions may be
  invisible in raw text.

## Verbs

- Dictionary verb entries are usually given by stem and infinitival form.
- Infinitives commonly take `ke-` or `ki-` class prefixes.
- These prefixes identify two major verb classes.
- Infinitive `ke-` / `ki-` forms are used with human actors.
- Verbs whose actors are inanimate may be listed with `ko-` instead.
- A short `ko-` corresponds to the `ke-` class; a long `ko:-` corresponds to the
  `ki-` class in phonological transcription.

## Verb Derivation

- Nandi has rich verbal derivation.
- Derived verb forms may express ideas such as:
  - instrument
  - reciprocal action
  - causative meaning
  - dative/benefactive meaning
  - motion toward the speaker
  - motion away from the speaker
- Motion toward is called ventive.
- Motion away is called itive.
- Derived forms may not always be transparently predictable from the simple
  root, so source examples should be trusted.

## Syntax and Translation

- Nandi has no direct equivalents of English articles `the`, `a`, or `an`.
- English translations may add articles for fluency; do not infer that an
  article exists in the Nandi sentence.
- Subjects and objects can be understood from context in Nandi.
- English translations may add implicit subjects or objects in parentheses.
- In simple Nandi sentences, the verb often comes first.
- Subject and object may follow the verb, and their order may differ from the
  English translation.
- Do not force English word order onto Kalenjin/Nandi generation.

## Synthetic Data Guidance

- Keep `actual_sentence` exactly as source text unless cleaning whitespace.
- Use `translatedText` as a translation, not as a word-by-word alignment.
- Preserve `domain` metadata because vocabulary and phrasing may vary by topic.
- When generating prompts, ask for grounded translation, explanation, or
  retrieval tasks rather than inventing unsupported grammar.
- When generating answers, mention uncertainty if tone, vowel length, dialect,
  or orthography affects interpretation.
- Do not hallucinate tone marks, long-vowel marks, or phonological
  transcriptions unless the source provides them.
- For validation, accept spelling variation in stop consonants and vowel
  notation when the source supports it.

## Useful Validation Checks

- A generated row should not claim Nandi has English-style articles.
- A generated row should not assume Kalenjin and Nandi are perfectly identical.
- A generated translation should not require English word order to match Nandi
  word order.
- A generated explanation should preserve uncertainty around tone and vowel
  length when those are not visible in the source sentence.
- A generated answer should not normalize `kip-`, `chep-`, `ng'`, doubled
  vowels, or stop-consonant spellings without a reason.
