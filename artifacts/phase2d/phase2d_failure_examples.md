# Phase 2d: representative retrieval changes

These notes cover questions where question-specific retrieval (condition A) placed the annotated supporting paragraph in the top three, and the training-wide corpus (condition D) did not. They are a mechanism check, not a new annotation of answer correctness. Ranks are within the condition's own candidate set. Every supporting paragraph below is present in the wide index, so these are ranking failures.

The wide index contains every paragraph from conditions A and B. Adding paragraphs cannot move an annotated support upward except on an exact similarity tie. Across 600 gold-bridge hops there were no such recoveries. The cases that look like improvements are different: a non-annotated page answers the subquestion more directly than the paragraph MuSiQue marked as support.

## Just outside the top-three cutoff

**2hop__161049_34874, pilot, hop 2.** Query: "What had the Japanese failed to capture?" The annotated Pacific War paragraph is rank 1 among the question's own pages and rank 4 in the wide corpus (score 0.691). Ahead of it are Surrender of Japan (0.709), a different Pacific War section (0.694), and Occupation of Japan (0.693). The query does not name the objective the Japanese failed to take, so several Japan-at-war pages outscore the annotated section. Recall@10 would still count this hop as retrieved.

**2hop__377365_61952, development, hop 1.** Query: `For "Star Wars: The Clone Wars", identify the following: creator.` The annotated 2008-series page is rank 3 in the question pool and rank 4 in the wide corpus. The pages immediately above it are other Star Wars and Clone Wars sections. This is a cutoff miss among near-duplicate titles, not a miss of the topic.

**2hop__72949_62561, development, hop 1.** Query: "which nation is know as land of morning calm." The annotated Korea page moves from rank 2 to rank 4. Names of Korea stays at rank 1. Kubrat Knoll and Wakenaam, which mention "calm" in unrelated senses, slip in above Korea once the corpus is no longer restricted to the question.

## A more relevant page outranks the annotated support

**2hop__135584_34638, pilot, hop 2.** Query: "When did Julius Caesar die?" In the 20-paragraph pool, Roman Republic is rank 1 and states that Caesar was assassinated in March 44 BC. In the wide corpus that same paragraph is rank 9. The top two hits are Assassination of Julius Caesar (0.725) and Ides of March (0.725), both of which state the date directly. A different Roman Republic section, which does not contain the death sentence, ranks third. Support recall falls. The retrieved evidence is more specific than the annotated paragraph.

**2hop__18025_18027, pilot, hop 2.** Query: "In what year was Premier League created?" The annotated support is an Arsenal F.C. section, rank 1 in the question pool and rank 26 in the wide corpus. The top of the wide ranking is a run of Premier League pages, including the 17 July 1991 Founder Members Agreement and the 27 May 1992 formation of the league. The annotated club page is not the best available evidence for this query.

**2hop__543102_77478, pilot, hop 2.** Query: "when was the last time New York Giants won a superbowl." The annotated New York Giants page falls from rank 1 to rank 7. Super Bowl XLII, Super Bowl XXXV, and List of New York Giants seasons rank above it. Again the wide corpus prefers pages about the event over the page MuSiQue labeled as support.

**2hop__25478_69291, development, hop 2.** Query: "when did Puerto Rico became independent from spain." History of Puerto Rico falls from rank 3 to rank 19. Independence movement in Puerto Rico and other History of Puerto Rico sections occupy the top. The miss is competition among pages about the same event, and the annotated section is not the highest-scoring one.

## Similar names and ambiguous relations

**2hop__697027_13728, pilot, hop 1.** Query: `For "Melvin Purvis", identify the following: employer.` The annotated page is Dillinger (1973 film). It is rank 1 in the question pool only because the other 19 pages are weakly related (top score 0.497). In the wide corpus the same page is rank 3167. The top hits are Purvis Young, Melvin Ember, and Colin Meloy: shared name fragments, not the FBI agent. The relation "employer" does not name an organization, so the encoder matches other biographical lead sentences.

**2hop__697027_13728, pilot, hop 2.** Query: "How did the FBI respond to requests to release information beyond the initial press release?" The annotated Federal Bureau of Investigation section falls from rank 1 to rank 11. The entire top five are other sections of the same article. The query is specific enough to find the article and too coarse to find the annotated section. This hop would be recovered at depth 10 and is not recovered at depth 3.

**2hop__189261_178527, development, hop 2.** Query: `For "Washington County", identify the following: shares border with.` The annotated page, Lanham, Kansas and Nebraska, is rank 1 in the question pool and rank 60 in the wide corpus. The top hits are Washington County, Maryland; King County, Washington; Boistfort, Washington; Washington County, Maine; and Washington County, Wisconsin. "Washington County" is not a unique entity, and "shares border with" does not say which state. The question pool never contained those other counties, so the ambiguity was invisible there.

**2hop__680238_39199, development, hop 1.** Query: `For "Arthur Bliss", identify the following: military branch.` The annotated page is Wilfrid Spender, rank 2 among the question's pages and rank 222 in the wide corpus. Alexander Bliss, George R. Bliss, and Royal Flying Corps rank above it. The template names a person and a relation, and many other Bliss biographies match the name more strongly than the annotated page matches the relation.

**2hop__654334_829081, development, hop 2.** Query: `For "Knoxville", identify the following: capital of.` The annotated Knoxville City-County Building page moves from rank 1 to rank 4, just outside the cutoff. Liberty, Tennessee and Charles McClung McGhee, both tied to Knoxville in other ways, rank above the building page. Tennessee itself is fifth. The relation "capital of" is easy to confuse with other Knoxville or Tennessee pages.

## Underspecified wording

**2hop__25985_864388, diagnostic sample, hop 1.** Query: "What is the dominant scheme for internal processing?" The annotated Unicode page is rank 3 in the question pool and rank 58 in the wide corpus. The wide top five are Emotion, a programming-languages journal, Scheme (the programming language), inter-process communication, and Database. The subquestion does not mention Unicode. Inside a 20-paragraph list the correct page can still finish third. Against the training corpus, "scheme" and "processing" match many unrelated technical pages.

**2hop__33326_81382, development, hop 1.** Query: "What territory has been suggested as a new addition to the United States?" The annotated 51st state page is rank 3 in the question pool. In the wide corpus a different 51st state section is rank 1, and the annotated section is rank 63. Gadsden Purchase and Colorado Territory also outrank it. The query is answerable from several annexation pages, and the labeled section is not the one the retriever prefers.

## What these cases have in common

Of the 86 hops that were hits at depth 3 under condition A and misses under condition D, 37 have the annotated paragraph at rank 4–10 and 49 rank it beyond 10. The near misses are mostly duplicate sections of the right article, or a more specific page on the same event. The far misses are mostly ambiguous entity names, relation templates that do not name the answer type, and second-hop questions whose wording is generic once the bridge entity has been substituted. Year-valued questions are over-represented in the drops relative to date-valued questions, which fits the "when was X" pattern competing with many timeline pages. That split is descriptive; the samples for year, date, and number are small.

The wide corpus sometimes returns a better passage than the annotated support. Support recall treats that as a failure. A later reader experiment should not equate every support miss with an absence of usable evidence.
