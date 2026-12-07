# Translation Style Guide (`STYLE.md`)

## 1. Core Principles
- **Accuracy first:** Preserve the exact meaning, nuance, and logical flow of the source text. Do not add commentary, summarize, or skip sentences unless explicitly instructed.
- **Natural Burmese:** Write clear, idiomatic, modern Burmese that reads smoothly without sounding like literal word-for-word machine translation.
- **Complete output:** Translate every line/paragraph in the target file. If an input is long, translate in chunks/sections and append cleanly so nothing is omitted.

## 2. Tone & Register
- **Default register:** Clear, informative, natural Burmese suitable for articles, books, and technical/general documents.
- **Adjust per project:** Specify whether a given document should be formal/academic, conversational, literary, or technical before starting.

## 3. Terminology & Proper Nouns
- **Technical terms:** Keep widely recognized English technical terms in English or pair them with Burmese only when helpful (e.g., `API`, `Node`, `Prompt`, `Context`, `Database`). Stay consistent across the entire document.
- **People, places, and titles:** Keep personal names, brand names, and established proper nouns recognizable (transliterate consistently in Burmese or retain standard spelling as preferred for the project).
- **Project Glossary:**
  - `[Source Term]` → `[Preferred Burmese / Form]`
  - `[Source Term]` → `[Preferred Burmese / Form]`

## 4. Formatting & Structure
- Preserve original structure where possible: headings (`#`, `##`, `###`), bullet lists, numbered lists, quotes, and code blocks.
- Do **not** translate code snippets, commands, file paths, URLs, or variable names inside backticks or code blocks.
- Save translated outputs as separate files (for example, `chapter01_mm.md` or `document_mm.txt`) rather than overwriting the source text.

## 5. Handling Ambiguity & Extraction Artifacts
- If OCR or PDF/ePub/DOC text extraction produced broken line wraps or garbled characters, infer the intended sentence cleanly when clear; if genuinely unreadable, mark `[unreadable: ...]` instead of guessing wildly.
- Keep numbers, dates, units, and citations intact.
6. Context-Aware Translation

- Translate complete semantic units rather than isolated sentences.
- Use surrounding paragraphs and section context to resolve ambiguity.
- Preserve references, pronouns, causal relationships, and logical transitions.
- Maintain consistent meaning across chapters.
- Do not simplify technical explanations unless explicitly requested.

7. Images, Figures, and Diagrams

- Preserve all original images, diagrams, and illustrations.
- Never silently remove, replace, or modify visual assets.
- Translate figure captions, labels, annotations, and explanatory text where possible.
- Preserve figure numbers and references in the main text.
- If text embedded in an image cannot be safely translated, preserve the original image and report it for manual review.
- Never reconstruct a diagram based on assumptions.

8. Mathematical and Scientific Content

- Preserve all mathematical equations, symbols, and scientific notation exactly.
- Preserve LaTeX, MathML, and OMML structures whenever possible.
- Do not translate variable names, operators, formula identifiers, or equation references.
- Translate surrounding explanations and descriptive text.
- Preserve equation numbering, units, and mathematical relationships.
- Flag corrupted or ambiguous formulas for manual verification instead of guessing.

9. Tables, Charts, and Data

- Preserve table structure, row order, column order, and merged cells.
- Translate table headers, descriptions, and explanatory notes.
- Preserve numerical values, dates, units, and statistical notation.
- Translate chart titles, axis labels, legends, and annotations where possible.
- Never alter source data during translation.

10. Burmese Language and Typography

- Use standard Unicode Burmese encoding exclusively.
- Never produce Zawgyi-encoded output.
- Use natural Burmese sentence structure and appropriate punctuation.
- Maintain readable spacing between Burmese text, English terms, and numerical expressions.
- Preserve standard English abbreviations and technical notation.
- Avoid unnecessary transliteration of established English technical terminology.

11. Translation Consistency

- Maintain a project-wide glossary of approved terminology.
- Reuse previously approved translations across chapters.
- Preserve the intended distinction between similar technical terms.
- Record unresolved terminology decisions for later review.
- Do not silently change approved terminology.

12. Translation Quality Assurance

- Verify that every source text block has a corresponding translation or an explicit exclusion reason.
- Detect missing, duplicated, or reordered paragraphs.
- Compare numbers, dates, units, citations, and equations against the source.
- Check heading hierarchy, figure references, table structure, and cross-references.
- Identify untranslated text and OCR extraction errors.
- Report uncertain translations rather than inventing missing information.
- Validate the final document by reopening and rendering the generated output.

13. Translation Integrity and Reporting

- Preserve the original source file unchanged.
- Keep translation progress and block-level processing status.
- Support safe resume and retry after interrupted operations.
- Record unresolved issues, OCR failures, and unsupported elements.
- Generate a final QA report listing completed sections, skipped content, and items requiring manual review.
- Never claim that a document is fully translated or verified if any content remains unchecked.
