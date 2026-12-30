# Finding a specific line in a README

Does keeping the first vector hit help find the source of a technical answer? Each example below uses **six test questions about one public README**. For each question, I chose one target line before running retrieval. I used AI assistance to prepare the queries and analysis. A hit means a passage from that line appears in the first one or three results. Other lines might also answer the question. A missed line does not necessarily mean a wrong answer.

Each nonempty line except triple-backtick fences is a separate turn in a single session. The input is raw Markdown, including code, links and repeated headers. Ingra splits long lines into parts using its usual splitter. This deliberately isolates how well the methods can rank short, specific references. Grouping by section or combining comments with commands could give different results.

- **BM25** uses lexical matching. **E5** ranks by multilingual E5-small similarity.
- **Graph** uses Ingra’s learned ranking with the default transfer checkpoint, before prompt packing or filtering.
- **E5 first** moves the top vector result to the front of the graph ranking and keeps the remaining order.
- **Alternate** takes turns drawing from E5 and the graph, skipping duplicate part IDs.

These are small examples for debugging retrieval. No LLM generated or graded answers. None of the projects below was installed or benchmarked. All retrieval ran in Ingra 1.1 on CPU. The line identifiers refer to the unmodified files at the linked revisions.

## Reproduce a case

Install Ingra 1.1 with the memory extra. Download the README at the linked revision and run the script from this directory. The first call may fetch the E5 model. Only the question goes to the retriever. The line number is checked after ranking. Small numerical differences or ties may affect exact ranks.

```bash
python check.py itayinbarr/little-coder /path/to/README.md
```

[Questions and revisions](questions.csv) · [Full rank data](ranks.csv) · [Ingra selector guide](../../docs/SELECTORS.md)

## little-coder

[Source README](https://github.com/itayinbarr/little-coder/blob/ae68596589681b1ec0a2d4d30af8cb834ac7bac1/README.md) · 386 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| Where will the coding agent look for my files when it starts? | [68](https://github.com/itayinbarr/little-coder/blob/ae68596589681b1ec0a2d4d30af8cb834ac7bac1/README.md#L68) | 18 | 1 | 6 | 1 | 1 |
| Which port does the desktop model server from LM Studio use? | [155](https://github.com/itayinbarr/little-coder/blob/ae68596589681b1ec0a2d4d30af8cb834ac7bac1/README.md#L155) | 1 | 2 | 2 | 2 | 2 |
| Where is the bundled list of available models kept? | [197](https://github.com/itayinbarr/little-coder/blob/ae68596589681b1ec0a2d4d30af8cb834ac7bac1/README.md#L197) | 11 | 1 | 3 | 1 | 1 |
| Which file controls the size of the context for each model? | [302](https://github.com/itayinbarr/little-coder/blob/ae68596589681b1ec0a2d4d30af8cb834ac7bac1/README.md#L302) | 5 | 4 | 7 | 7 | 5 |
| How do I temporarily change how many tokens the agent can spend thinking? | [304](https://github.com/itayinbarr/little-coder/blob/ae68596589681b1ec0a2d4d30af8cb834ac7bac1/README.md#L304) | 2 | 1 | 2 | 1 | 1 |
| What is the minimum version of Node I need? | [492](https://github.com/itayinbarr/little-coder/blob/ae68596589681b1ec0a2d4d30af8cb834ac7bac1/README.md#L492) | 1 | 1 | 1 | 1 | 1 |

![First and top-three results by method and the rank of each of the six source lines for little-coder.](../../docs/assets/v11/little-coder.png)

## ShellGPT

[Source README](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md) · 334 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| Where are saved conversations kept on disk? | [167](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md#L167) | 108 | 1 | 1 | 1 | 1 |
| How do I see the names of all my chat sessions? | [215](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md#L215) | 6 | 2 | 1 | 2 | 2 |
| How can I print the entire transcript of just one conversation? | [222](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md#L222) | 13 | 1 | 4 | 1 | 1 |
| Where do I put a new custom function? | [293](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md#L293) | 1 | 1 | 1 | 1 | 1 |
| How do I bypass a previously saved answer to a repeated prompt? | [350](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md#L350) | 233 | 63 | 155 | 155 | 98 |
| What is the default setting for how many messages each chat remembers? | [367](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md#L367) | 268 | 20 | 154 | 154 | 33 |

![First and top-three results by method and the rank of each of the six source lines for ShellGPT.](../../docs/assets/v11/shell_gpt.png)

## Open Interpreter

[Source README](https://github.com/openinterpreter/openinterpreter/blob/60fe0c1209337e5b38000907ee2ea8139923c303/README.md) · 105 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| Which project was Open Interpreter forked from? | [47](https://github.com/openinterpreter/openinterpreter/blob/60fe0c1209337e5b38000907ee2ea8139923c303/README.md#L47) | 7 | 1 | 3 | 1 | 1 |
| How can I switch the harness during a session? | [49](https://github.com/openinterpreter/openinterpreter/blob/60fe0c1209337e5b38000907ee2ea8139923c303/README.md#L49) | 1 | 1 | 1 | 1 | 1 |
| Which SDK constructor option points to the interpreter executable? | [77](https://github.com/openinterpreter/openinterpreter/blob/60fe0c1209337e5b38000907ee2ea8139923c303/README.md#L77) | 8 | 6 | 8 | 8 | 9 |
| Which hidden folder holds application-specific settings and state? | [96](https://github.com/openinterpreter/openinterpreter/blob/60fe0c1209337e5b38000907ee2ea8139923c303/README.md#L96) | 1 | 2 | 6 | 6 | 3 |
| Which operating systems have native command sandboxing? | [110](https://github.com/openinterpreter/openinterpreter/blob/60fe0c1209337e5b38000907ee2ea8139923c303/README.md#L110) | 1 | 1 | 2 | 1 | 1 |
| How do I run the agent so an editor can connect over ACP? | [116](https://github.com/openinterpreter/openinterpreter/blob/60fe0c1209337e5b38000907ee2ea8139923c303/README.md#L116) | 1 | 1 | 1 | 1 | 1 |

![First and top-three results by method and the rank of each of the six source lines for Open Interpreter.](../../docs/assets/v11/openinterpreter.png)

## Atomic Agent

[Source README](https://github.com/AtomicBot-ai/atomic-agent/blob/50b410e4e654cb86ba0a5973cd259f63fc7dd4db/README.md) · 665 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| What database and full-text index are used to recall notes? | [333](https://github.com/AtomicBot-ai/atomic-agent/blob/50b410e4e654cb86ba0a5973cd259f63fc7dd4db/README.md#L333) | 1 | 1 | 1 | 1 | 1 |
| When memories are removed, is usefulness or age more important? | [338](https://github.com/AtomicBot-ai/atomic-agent/blob/50b410e4e654cb86ba0a5973cd259f63fc7dd4db/README.md#L338) | 1 | 1 | 2 | 1 | 1 |
| How do I export the agent's notes to an Obsidian vault? | [340](https://github.com/AtomicBot-ai/atomic-agent/blob/50b410e4e654cb86ba0a5973cd259f63fc7dd4db/README.md#L340) | 1 | 1 | 1 | 1 | 1 |
| What is the option for enabling approved shell runs in the MCP server? | [725](https://github.com/AtomicBot-ai/atomic-agent/blob/50b410e4e654cb86ba0a5973cd259f63fc7dd4db/README.md#L725) | 14 | 1 | 48 | 1 | 1 |
| How can I tell if a session's prompt prefix has drifted? | [806](https://github.com/AtomicBot-ai/atomic-agent/blob/50b410e4e654cb86ba0a5973cd259f63fc7dd4db/README.md#L806) | 2 | 1 | 3 | 1 | 1 |
| How can the agent attach to a browser that is already running? | [938](https://github.com/AtomicBot-ai/atomic-agent/blob/50b410e4e654cb86ba0a5973cd259f63fc7dd4db/README.md#L938) | 1 | 1 | 1 | 1 | 1 |

![First and top-three results by method and the rank of each of the six source lines for Atomic Agent.](../../docs/assets/v11/atomic-agent.png)

## LLamaSharp

[Source README](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md) · 191 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| Which model file format does this library read? | [104](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L104) | 1 | 1 | 1 | 1 | 1 |
| Which property sets the length of the conversation the example remembers? | [126](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L126) | 3 | 1 | 1 | 1 | 1 |
| How do I choose the number of layers sent to the GPU? | [127](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L127) | 1 | 2 | 2 | 3 | 3 |
| How is the example's stored dialogue passed to a new session? | [139](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L139) | 2 | 1 | 1 | 1 | 1 |
| How do I limit the number of tokens in a reply? | [143](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L143) | 1 | 1 | 2 | 1 | 1 |
| How do I stop generation at the next user turn? | [144](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L144) | 1 | 1 | 2 | 1 | 1 |

![First and top-three results by method and the rank of each of the six source lines for LLamaSharp.](../../docs/assets/v11/LLamaSharp.png)

## llamafile

[Source README](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md) · 63 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| Which version introduced the new build system? | [29](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md#L29) | 1 | 1 | 1 | 1 | 1 |
| Which model does the quick start download? | [50](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md#L50) | 36 | 28 | 7 | 7 | 10 |
| How do I give the downloaded file permission to run on macOS? | [53](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md#L53) | 39 | 8 | 29 | 29 | 14 |
| What should I add to the filename to run it on Windows? | [65](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md#L65) | 1 | 1 | 3 | 1 | 1 |
| How large can a Windows executable be? | [67](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md#L67) | 4 | 1 | 2 | 1 | 1 |
| Where is the guide to packaging my own model into an executable? | [76](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md#L76) | 51 | 16 | 47 | 47 | 25 |

![First and top-three results by method and the rank of each of the six source lines for llamafile.](../../docs/assets/v11/llamafile.png)

## Open-LLM-VTuber

[Source README](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/992309c0aa19845960228f880013d4685fde93b5/README.md) · 88 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| What is the stated development status of version two? | [14](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/992309c0aa19845960228f880013d4685fde93b5/README.md#L14) | 6 | 1 | 1 | 1 | 1 |
| Can I chat without sending my conversations over the internet? | [67](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/992309c0aa19845960228f880013d4685fde93b5/README.md#L67) | 3 | 1 | 4 | 1 | 1 |
| How can I let clicks pass through the desktop character? | [76](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/992309c0aa19845960228f880013d4685fde93b5/README.md#L76) | 6 | 3 | 16 | 16 | 5 |
| Can I go back to an earlier conversation? | [79](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/992309c0aa19845960228f880013d4685fde93b5/README.md#L79) | 48 | 1 | 12 | 1 | 1 |
| Can the voice speak Japanese when my messages are in Chinese? | [80](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/992309c0aa19845960228f880013d4685fde93b5/README.md#L80) | 1 | 1 | 3 | 1 | 1 |
| What update command is recommended for installations newer than 1.0.0? | [109](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/992309c0aa19845960228f880013d4685fde93b5/README.md#L109) | 1 | 2 | 1 | 2 | 2 |

![First and top-three results by method and the rank of each of the six source lines for Open-LLM-VTuber.](../../docs/assets/v11/Open-LLM-VTuber.png)

## Maid

[Source README](https://github.com/Mobile-Artificial-Intelligence/maid/blob/60206bd164bbe271e74543cc616de5f2278da511/README.md) · 67 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| What engine is used for local inference without a network? | [39](https://github.com/Mobile-Artificial-Intelligence/maid/blob/60206bd164bbe271e74543cc616de5f2278da511/README.md#L39) | 1 | 1 | 1 | 1 | 1 |
| Which format can I use to move my chats between devices? | [43](https://github.com/Mobile-Artificial-Intelligence/maid/blob/60206bd164bbe271e74543cc616de5f2278da511/README.md#L43) | 3 | 1 | 1 | 1 | 1 |
| Which companion app can read replies aloud? | [46](https://github.com/Mobile-Artificial-Intelligence/maid/blob/60206bd164bbe271e74543cc616de5f2278da511/README.md#L46) | 38 | 7 | 2 | 2 | 3 |
| Does the application include advertising or telemetry? | [48](https://github.com/Mobile-Artificial-Intelligence/maid/blob/60206bd164bbe271e74543cc616de5f2278da511/README.md#L48) | 1 | 1 | 1 | 1 | 1 |
| What is the Android build command? | [79](https://github.com/Mobile-Artificial-Intelligence/maid/blob/60206bd164bbe271e74543cc616de5f2278da511/README.md#L79) | 1 | 2 | 2 | 2 | 2 |
| Where can I find the release APK after compilation? | [82](https://github.com/Mobile-Artificial-Intelligence/maid/blob/60206bd164bbe271e74543cc616de5f2278da511/README.md#L82) | 1 | 1 | 1 | 1 | 1 |

![First and top-three results by method and the rank of each of the six source lines for Maid.](../../docs/assets/v11/maid.png)

## ChatterUI

[Source README](https://github.com/Vali-98/ChatterUI/blob/4ae5fcc82af81de5e148f8ba3123989ac8d28dcf/README.md) · 67 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| What version of the character card format is supported? | [35](https://github.com/Vali-98/ChatterUI/blob/4ae5fcc82af81de5e148f8ba3123989ac8d28dcf/README.md#L35) | 1 | 1 | 2 | 1 | 1 |
| Can a single character have several separate conversations? | [36](https://github.com/Vali-98/ChatterUI/blob/4ae5fcc82af81de5e148f8ba3123989ac8d28dcf/README.md#L36) | 1 | 1 | 1 | 1 | 1 |
| Can I have the device read responses out loud? | [38](https://github.com/Vali-98/ChatterUI/blob/4ae5fcc82af81de5e148f8ba3123989ac8d28dcf/README.md#L38) | 4 | 1 | 5 | 1 | 1 |
| Which loading option makes a local copy for potentially faster startups? | [54](https://github.com/Vali-98/ChatterUI/blob/4ae5fcc82af81de5e148f8ba3123989ac8d28dcf/README.md#L54) | 1 | 1 | 3 | 1 | 1 |
| How can I use a big model file without duplicating it? | [55](https://github.com/Vali-98/ChatterUI/blob/4ae5fcc82af81de5e148f8ba3123989ac8d28dcf/README.md#L55) | 3 | 1 | 3 | 1 | 1 |
| What quantization is recommended for a recent Snapdragon phone? | [59](https://github.com/Vali-98/ChatterUI/blob/4ae5fcc82af81de5e148f8ba3123989ac8d28dcf/README.md#L59) | 1 | 1 | 1 | 1 | 1 |

![First and top-three results by method and the rank of each of the six source lines for ChatterUI.](../../docs/assets/v11/ChatterUI.png)

## RunAnywhere

[Source README](https://github.com/RunanywhereAI/runanywhere-sdks/blob/24152334681a50bcf95f75f745680f93f087bbbf/README.md) · 506 indexed passages

| Question | Source line | BM25 | E5 | Graph | E5 first | Alternate |
|---|---:|---:|---:|---:|---:|---:|
| Which object scopes voice playback in the speech pipeline? | [48](https://github.com/RunanywhereAI/runanywhere-sdks/blob/24152334681a50bcf95f75f745680f93f087bbbf/README.md#L48) | 1 | 1 | 1 | 1 | 1 |
| How does the runtime decide which engine to use on this device? | [53](https://github.com/RunanywhereAI/runanywhere-sdks/blob/24152334681a50bcf95f75f745680f93f087bbbf/README.md#L53) | 36 | 2 | 4 | 4 | 3 |
| Which module do I register for Apple-native embeddings in Swift? | [151](https://github.com/RunanywhereAI/runanywhere-sdks/blob/24152334681a50bcf95f75f745680f93f087bbbf/README.md#L151) | 1 | 1 | 1 | 1 | 1 |
| Which browser package handles embeddings and voice activity detection? | [312](https://github.com/RunanywhereAI/runanywhere-sdks/blob/24152334681a50bcf95f75f745680f93f087bbbf/README.md#L312) | 3 | 2 | 3 | 4 | 3 |
| Where does the actual inference run in an Electron application? | [342](https://github.com/RunanywhereAI/runanywhere-sdks/blob/24152334681a50bcf95f75f745680f93f087bbbf/README.md#L342) | 13 | 1 | 3 | 1 | 1 |
| What command serves a model through the OpenAI API on port 8080? | [393](https://github.com/RunanywhereAI/runanywhere-sdks/blob/24152334681a50bcf95f75f745680f93f087bbbf/README.md#L393) | 1 | 1 | 1 | 1 | 1 |

![First and top-three results by method and the rank of each of the six source lines for RunAnywhere.](../../docs/assets/v11/runanywhere-sdks.png)
