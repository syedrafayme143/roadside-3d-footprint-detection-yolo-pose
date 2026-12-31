README REQUIREMENTS FOR AI PROJECTS

Write clear, professional English for recruiters and engineers. Make the first screen answer three questions. What problem does this solve? What does the system do? What evidence shows it works?

1. Check the evidence
- Trace a real input through the active code to its output. Check entry points, notebooks, configuration, dependencies, tests, documentation and saved results as relevant.
- Verify existing claims against the implementation. Distinguish prototypes, simulations and deployed systems. Credit individual contributions only when documented.
- Never invent features, design motives, results, commands, URLs or licenses. Flag unresolved gaps in the chat. Keep placeholders and editing notes out of the README.

2. Organize the README
Use this order as a guide. Merge or omit sections that add little.
- Title and overview. Give the project a descriptive name. In 2-3 sentences, explain the user need, approach and output. Lead with the strongest verified finding if available.
- Demo. Show one representative input and output, screenshot, short GIF or video link near the top. A text example works well for a CLI or API.
- Key features. Highlight 3-5 distinct capabilities if the overview needs more detail.
- How it works. Explain the main components, data preparation, models and inference flow. Describe important engineering choices and trade-offs. Group core technologies by purpose.
- Evaluation. State the dataset or simulator, test split or scenarios, sample size, metrics, units and relevant hardware when known. Compare methods under equivalent conditions. Explain the main finding and its limits. Link to supporting results or evaluation code. If scores are unavailable, explain what can be tested.
- Quick start. List prerequisites and show how to install dependencies, obtain data or model weights and configure environment variables using safe examples. Show the shortest runnable path from the project root to an expected output. Label the shell. Add training, evaluation and test commands where useful. Mention paid services or special hardware.
- Navigation and limits. Link key files or show a short annotated directory tree. Describe concrete failure cases or constraints. Separate documented future work from working features. Link existing licensing and credit relevant datasets, models or upstream work.

3. Choose visuals deliberately
- Use a compact Mermaid diagram for component interactions or a flowchart for processing steps. Include both only if they answer different questions. Match the code.
- Use tables for exact values and plots for patterns. Examples include a confusion matrix for classification, annotated predictions for vision, reward across episodes for reinforcement learning, or retrieval quality versus latency for search.
- Use only verified, shareable assets. Label axes, units and legends. Add descriptive alt text and a short takeaway. Keep labels readable in light and dark themes. Avoid duplicate charts and decorative images.

4. Edit and verify
- Use one # title, logical ## and ### headings, short paragraphs, bullets, aligned tables, fenced code with language tags and relative links. Add a table of contents for longer pages. Link detailed documentation.
- Remove hype, generic theory, repeated content and unnecessary badges or emojis. Exclude secrets, personal data and confidential details from text and visuals.
- Check filenames, path case, anchors, diagram syntax, CLI flags, metric values and Markdown formatting. Report untested commands honestly in chat.
