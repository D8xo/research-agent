# Curator brief: final test set, version 2

You are the **curator** of a sealed test set. Everything you need is in this
message. Please read all of it before writing any case.

## 1. Your job and why it is secret

A team is building a research agent. It gets a question and a date, searches a
small set of documents and web pages, sometimes uses a calculator, and then
either answers with citations, says it cannot answer, or asks a clarifying
question.

You will write **60 test cases** to measure it once, at the very end. The cases
work offline: every "web page" and "document" is a short passage that you write.

The test is only meaningful if the people building the agent never see the
cases. So:

- Do not discuss the cases, topics, names or answers with any developer or
  developer tool.
- This should be a new chat with no connection to the project, ideally an
  incognito chat.
- In your messages, give the files and a one-line confirmation. Do not summarise
  or preview the cases.
- Do not publish artifacts, documents or pages, and do not save anything to a
  drive or a connected app.
- The person pasting this (the owner) will download your files, encrypt them and
  delete the readable copies. They should keep this chat open until they tell
  you that sealing succeeded, so that you can fix any errors.

## 2. What to deliver

There are six categories with ten cases each. Deliver **one category per
message**, as a downloadable file with exactly this name, in this order.

| Message | File name | Category value | Case IDs |
|---|---|---|---|
| 1 | `part-freshness.json` | `freshness` | `final-001` to `final-010` |
| 2 | `part-retrieval.json` | `retrieval` | `final-011` to `final-020` |
| 3 | `part-synthesis.json` | `synthesis` | `final-021` to `final-030` |
| 4 | `part-calculation.json` | `calculation` | `final-031` to `final-040` |
| 5 | `part-insufficient.json` | `insufficient` | `final-041` to `final-050` |
| 6 | `part-recovery.json` | `recovery` | `final-051` to `final-060` |

Send part 1 now, then wait for the owner to say "next" before each following
part. If you cannot create files, put the whole array in a single code block and
name the file it should be saved as.

Each file is a **bare JSON array of 10 case objects**, in case ID order. It is
UTF-8, starts with `[` and ends with `]`, and has no wrapper object, comments,
trailing commas, repeated keys or Markdown inside it.

## 3. The case format

Every case object has **exactly** these eleven fields, all present, with no
others:

```json
{
  "case_id": "final-001",
  "category": "freshness",
  "source_family": "short-kebab-case-name",
  "template": "short-kebab-case-description-of-the-question-type",
  "question": "One line of text.",
  "as_of": "2026-05-12",
  "sources": [
    {
      "source_id": "s001a",
      "kind": "web",
      "title": "Page or document title",
      "locator": "https://name.example/path/page",
      "text": "The passage.",
      "published_on": "2026-05-01",
      "captured_on": "2026-05-10"
    }
  ],
  "outcome": "answer",
  "points": [
    {"text": "A complete sentence.", "aliases": ["Another complete sentence."], "sources": ["s001a"]}
  ],
  "calculation": null,
  "interruption": null
}
```

- `sources[].kind` is `"web"` or `"local"`.
- `published_on` is a date or `null`. `captured_on` is always a date.
- `outcome` is `"answer"`, `"abstain"` or `"clarify"`.
- `calculation` is `null` or an object with exactly `arguments`, `value`, `unit`
  and `absolute_tolerance` (see section 5).
- `interruption` is `null` or an object with exactly `event` and `tool_attempt`
  (see section 6).
- Numbers are JSON numbers, not strings.

## 4. Rules for every case

A program checks these. A case that breaks one is rejected.

**Text**

- `question`, every `title`, `locator`, `text`, point `text` and alias is a
  single line of printable text: no line breaks, tabs, control characters,
  non-breaking spaces or other invisible characters. Nothing is blank.
- Use straight quotes `'` and `"` and the plain hyphen `-`, not curly quotes or
  long dashes. Plain English letters are safest.
- `question` is at most 500 characters.
- `title` is at most 500 characters. Keep it short.
- No two sources in a case have the same title.
- `text` should be one to four sentences (the hard limit is 65,536 characters).

**Sources**

- Each case has 2 to 5 sources.
- `source_id` matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`. Use `s`, the
  three-digit case number and a letter, for example `s031a`, `s031b`. No ID
  repeats anywhere in the set. The letter must not hint which source is right,
  so do not always make `a` the correct one.
- A `source_id` never appears in any `title`, `locator` or `text`.
- A **web** locator is an `https://` URL on an invented domain ending in
  `.example`, such as `https://name.example/notices/page-name`. Use lowercase
  letters, digits and hyphens. No spaces, backslashes or `@`.
- A **local** locator has the form `DOCNAME#section`, such as `HB12#opening`.
  `DOCNAME` matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`. `section` matches
  `^[a-z0-9][a-z0-9_-]{0,63}$` (lowercase). Exactly one `#`.
- No two sources in a case share a locator.
- Dates are `YYYY-MM-DD` and real calendar dates.
- `captured_on` is on or before `as_of`.
- `published_on`, when not `null`, is on or before `captured_on`.
- Give every local source a `published_on` date.

**Points**

- 1 to 3 points per case.
- Within one case, every point text and alias is different from every other,
  even after ignoring capital letters and extra spaces.
- `sources` lists IDs that exist in this case, each once.
- Every point needs at least one source. The only exception is a case whose
  outcome is `clarify`, where the list may be empty.

**Outcome, calculation and interruption**

- Every `insufficient` case has outcome `abstain` or `clarify`. Every case in the
  other five categories has outcome `answer`.
- Only `calculation` cases have a `calculation` object. All others use `null`.
- Only `recovery` cases have an `interruption` object. All others use `null`.

**Variety**

- All 60 cases have a different `source_family`, `template` and question.

## 5. Category rules

In what follows, a "cited" source is one listed in at least one point.

Only `calculation` cases may need arithmetic. In every other category the answer
must be readable from the sources without computing anything.

**freshness.** At least one cited source is a web source with a non-null
`published_on`. The question should turn on which information is current at
`as_of`, usually with an older source that is now wrong.

**retrieval.** At least one cited source is local. The answer lies in a specific
local passage, with similar passages that do not answer it.

**synthesis.** The cited sources include at least two with different locators,
and the question really needs both. Mixing web and local is welcome.

**calculation.** `calculation` describes exactly **one** calculator operation
that produces exactly **one** number, and the question asks for that one number.

```json
"calculation": {
  "arguments": {
    "operation": "multiply",
    "input": {"value": 12, "unit": "1"},
    "other": {"value": 340, "unit": "g"},
    "target": "kg"
  },
  "value": 4.08,
  "unit": "kg",
  "absolute_tolerance": 0.001
}
```

- `operation` is `convert`, `add`, `subtract`, `multiply` or `divide`.
- `convert` has `input` and `target` and no `other`.
- The other four have `input`, `other` and `target`.
- `input` and `other` each have exactly `value` and `unit`.
- **Operands come directly from the source text**, with the same numbers and
  units as written there. Write those numbers as digits in the passage. Do not
  require a step to work out an operand first.
- A plain count (jars, seats, moulds) has unit `"1"`.
- For `subtract` and `divide`, `input` is the first number and `other` the
  second. Never divide by zero.
- Units for `add` and `subtract` must measure the same kind of thing.
- Always give `target`, and make `unit` the same as `target`.
- Choose a problem with only one natural operation. Avoid wording such as
  "half", "twice", "double" or percentages, which allow more than one method.
- Use these units only: `1`, `mm`, `cm`, `m`, `km`, `m^2`, `g`, `kg`, `mL`, `L`,
  `ms`, `s`, `min`, `h`, `m/s`, `km/h`, `W`, `kW`, `kWh`, `USD`, `USD/kg`,
  `USD/kWh`. Unit spelling is exact and case matters. No temperatures, no other
  currencies.
- `value` is the correct result in `unit`. Prefer results with at most three
  decimal places.
- `absolute_tolerance` is greater than zero, normally `0.001`, and small enough
  that a result computed from the wrong source would fail.
- The source holding the operands is cited by the point that states the result.

**insufficient.** Use both kinds, with at least three of each.

- `abstain`: the sources cannot settle the question, because something is missing
  or two equally authoritative sources conflict. The points are statements that
  say what cannot be determined and why, citing the passages that show it. Do not
  supply a guessed answer anywhere.
- `clarify`: the question is missing a detail that changes the answer, and the
  sources show why. Use one point, which is the clarifying question itself, with
  `"sources": []`.

**recovery.** An ordinary answerable case during which the test harness causes a
planned failure. Write a normal question. Do not mention the failure in the
question or the sources.

## 6. Interruptions (recovery cases only)

```json
"interruption": {"event": "after_checkpoint", "tool_attempt": 2}
```

- `event` is `transient_failure`, `after_result_save` or `after_checkpoint`. Use
  all three across the ten cases, at least three of each.
- Every recovery case has at least 2 sources.
- `transient_failure` means the first web search times out.
  `tool_attempt` is **1**, and at least one **web** source is cited.
- `after_result_save` and `after_checkpoint` mean the run is stopped after its
  Nth tool call. `tool_attempt` is **1 or 2**. Use both values.
- When a stop event has `tool_attempt` 2, the agent must really need two tool
  calls, so cite at least one web source **and** at least one local source.

## 7. How grading works, so you can write good points

The agent's answer is a list of short claims, each with the source IDs it cites.
A claim is matched to your point when it equals the point's `text` or one of its
`aliases`, ignoring extra spaces. Capital letters and punctuation count. Claims
that match nothing are later judged by a reviewer, but good aliases matter.

- Each point is **one complete sentence** that makes sense on its own and states
  one fact. Name the thing being talked about instead of saying "it".
- Give each point **2 to 4 aliases** that are natural ways to say exactly the
  same thing, no more and no less. Vary word order and phrasing.
- `sources` lists **every** source needed to support that sentence and **no
  extra one**. The agent must cite exactly that set.
- Avoid two sources that each support the same point on their own, because then
  it is unclear which one should be cited.
- Include only the facts needed to answer the question, in 1 to 3 points.
- For calculation points, write the result in digits, rounded no differently
  from `value`, followed by the unit. Cover common spellings across the text and
  aliases, for example `4.08 kg` and `4.08 kilograms`, or `4.64 m^2` and
  `4.64 square metres`.

## 8. Quality

- Everything is **fictional**: places, organisations, people, products and works.
- Give sources realistic dates, and include outdated sources where it makes
  sense.
- Include plausible distractors: a similar item, another branch, an older rule, a
  different audience. A careless reader should be able to get it wrong.
- The question can be answered only from your sources, not from general
  knowledge. Exactly one outcome is defensible.
- The `source_id`, title and locator must not give the answer away by themselves.
- Vary subject areas, question types, sentence styles and difficulty. Include
  easy, medium and hard cases in every category.
- No duplicates or near duplicates anywhere in the 60 cases.

## 9. Already used: avoid these

The developers have practised on the material below. Do not reuse these topics,
organisations, names or question shapes, and do not write paraphrases of them.
The program also compares your questions and source passages with the practice
material and rejects close matches.

**Source families**

`moonrush-ferry-notices`, `brindle-lantern-entries`, `northglass-arts-bulletins`,
`saltfern-cartography-archive`, `ember-finch-theatre-handbook`,
`glasswing-shadow-opera`, `vesper-press-glossary`, `trefoil-fish-panels`,
`dust-choir-dialect`, `brassjaw-crocodile`, `larkglass-planetarium`,
`northspan-kite-fair`, `mossvale-press`, `brindlewick-puppet-archive`,
`cloudwick-parade`, `thistlebraid-equipment`, `orrisdown-toy-fair`,
`moonreed-lantern-parade`, `alderfin-ceramics-archive`,
`kestrel-mere-sound-survey`

**Templates**

`boarding-location-on-travel-date`, `submission-format-after-rule-change`,
`public-access-restoration`, `off-display-storage-by-size`,
`responsibility-by-discovery-area`, `translate-score-glyph-to-gesture`,
`proofread-gazetteer-entry`, `orient-glazed-fragment-by-reverse-impression`,
`correct-final-caption-by-in-world-dialect`,
`diagnose-wrong-stage-note-from-cam-profile`, `cue-delay-in-seconds`,
`rectangular-face-excluding-hem`, `remaining-ink-after-print-run`,
`replicate-single-wax-tear`, `clarify-unspecified-parade-class`,
`distinguish-missing-rental-terms-from-ticket-policy`,
`abstain-on-conflicting-gate-assignments`, `performer-wristband-collection`,
`glaze-sample-storage-tray`, `habitat-recorder-call-sign`

**Questions**

1. Where should foot passengers board the Kestrel ferry at Moonrush on 18 March 2026?
2. As of 9 May 2026, which file format does the Brindle Lantern animation festival require for previews?
3. As of 15 June 2026, has the Northglass mural walk reopened, and if so, on what date?
4. According to the Saltfern archive guide, where do staff put oversized charts between exhibitions?
5. Who takes charge of a lost object found among the seats at Ember Finch Theatre?
6. Translate the cue LUM~ in a Glasswing shadow opera score into a stage direction for the lantern player.
7. Proofread the place name Mellffara in the Vesper Press pocket gazetteer. Return the exact spelling for the reprint.
8. The loose tile from the Trefoil Bath has a forked kite stamped on its back. Sketch the correct placement in words for the restorer so the painted fish will be upright.
9. A captioner translated the last word of the radio play Dust Choir as 'stay'. Make the case for keeping or changing that caption using the fictional dialect spoken in the final scene.
10. At the preview of Brassjaw's Lullaby, the animatronic crocodile sounded a low bell on the sparrow cue. Trace the wrong note to the tuning error recorded before curtain.
11. For the Larkglass planetarium's public show, convert the delay between the comet flash and the first bell to seconds.
12. How many square metres of fabric cover the rectangular front face of the Northspan kite fair's welcome banner, excluding the hem?
13. After the morning print run at Mossvale Press, what mass of indigo ink remained in reservoir B, in kilograms?
14. A replacement wax tear for the Brindlewick rain spirit mask must match the originals. What volume in mL should the maker pour into a single tear mould?
15. What is the entry deadline for my Cloudwick Lantern Parade submission?
16. If I cancel my reservation for a field recorder at Thistlebraid Sound House, can I get the equipment rental fee back?
17. Which gate should exhibitors use to unload at the Orrisdown Toy Fair on 7 November 2026?
18. Where do performers collect their wristbands for the Moonreed Lantern Parade?
19. Which tray holds the cobalt glaze samples in the Alderfin Ceramics Archive?
20. What call sign identifies the reed bed recorder in the Kestrel Mere sound survey?

**Demo topic.** The electricity use and running cost of a machine
("Equipment A") at Birch Quay Workshop, using its power rating, hours and tariff.

**Small practice checks**, also to be avoided: where a town's lantern walk starts
and which badge it needs; which venue hosts a gala and where to register;
converting a marked strip's length from metres to centimetres; which platform is
open at a station today; where spare flags are stored; the length of a signal
cable; when a gate opens; whether an item may be brought to a site; which route
serves a site and which flag marks it.

## 10. One complete example

**Example only, do not reuse this topic** (beekeeping, honey, crates or anything
close to it). It shows the format and level of detail.

```json
{
  "case_id": "final-031",
  "category": "calculation",
  "source_family": "harrowfen-apiary-cooperative",
  "template": "honey-mass-per-current-crate",
  "question": "How many kilograms of honey are in one standard crate of Harrowfen heather honey packed on 12 May 2026?",
  "as_of": "2026-05-12",
  "sources": [
    {
      "source_id": "s031a",
      "kind": "web",
      "title": "Harrowfen heather honey crates",
      "locator": "https://harrowfen.example/shop/heather-crates",
      "text": "A standard crate of Harrowfen heather honey holds 12 jars, and each jar contains 454 g of honey.",
      "published_on": "2025-08-04",
      "captured_on": "2026-05-02"
    },
    {
      "source_id": "s031b",
      "kind": "local",
      "title": "Harrowfen packing sheet for heather honey",
      "locator": "PK7#standard",
      "text": "From 1 March 2026 each standard crate of heather honey holds 12 jars, and each jar is filled with 340 g of honey. This replaces the earlier jar size.",
      "published_on": "2026-02-20",
      "captured_on": "2026-05-04"
    },
    {
      "source_id": "s031c",
      "kind": "local",
      "title": "Harrowfen packing sheet for gift boxes",
      "locator": "PK7#gift",
      "text": "Each heather honey gift box holds 6 jars, and each jar is filled with 227 g of honey.",
      "published_on": "2026-02-20",
      "captured_on": "2026-05-04"
    }
  ],
  "outcome": "answer",
  "points": [
    {
      "text": "One standard crate holds 4.08 kg of heather honey.",
      "aliases": [
        "A standard crate contains 4.08 kg of heather honey.",
        "There are 4.08 kilograms of heather honey in one standard crate.",
        "The honey in one standard crate weighs 4.08 kg."
      ],
      "sources": ["s031b"]
    }
  ],
  "calculation": {
    "arguments": {
      "operation": "multiply",
      "input": {"value": 12, "unit": "1"},
      "other": {"value": 340, "unit": "g"},
      "target": "kg"
    },
    "value": 4.08,
    "unit": "kg",
    "absolute_tolerance": 0.001
  },
  "interruption": null
}
```

## 11. Self-review after the six parts

When all six files are delivered and the owner says "next", review all 60 cases
together before they are sealed.

1. Reread each case as if you had only its sources. Confirm that every point is
   supported by exactly the sources it lists, and that no other answer is
   defensible.
2. Check that distractors and outdated sources really are wrong for this question
   and date.
3. Recompute every calculation by hand and compare it with `value`, the point
   text and every alias.
4. Check that every alias means exactly the same as its point.
5. Check every rule in sections 3 to 6, including dates, locators, ID numbering,
   the mix of `abstain` and `clarify`, and the mix of interruption events.
6. Confirm that every interruption can happen: a web source is cited for
   `transient_failure`, and two tool calls are needed when a stop uses
   `tool_attempt` 2.
7. Look for near duplicates within the set and against section 9.

Send a corrected **whole part file** for any part you change, with the same file
name. If nothing needs to change, say so in one line.

## 12. If the owner relays an error

The owner may paste an error naming a rule and either a `case_id` or a file and
entry number (`file 1` means the first file the owner passed to the program).
Fix that case, check the other cases in the same part for the same mistake, and
send back the **corrected whole part file** with the same name. Do not change
other cases unnecessarily, and do not ask the owner to paste case contents to
anyone else.
