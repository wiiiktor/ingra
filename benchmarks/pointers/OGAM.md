# Where do server credentials and document embeddings live?

[Ingra 1.1 research notes](README.md) · Off Grid AI · Source retrieval only

I asked where the app stores a remote server key and where it stores document embeddings. A single vector search found [the project knowledge base](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L100) but missed [the system keychain](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L96).

I tested eight two-part lookups against the public README with a two-passage budget. Searching separately for each part found both target lines in this example. It also recovered the Android and iOS test frameworks. In total, whole-query E5 found all required lines **5/8** times. Separate searches reached **7/8**. Adjusting each passage’s score by removing one half of the question at a time also reached **7/8**.

The remaining miss is instructive. The question asks which engine transcribes speech. All three vector methods returned [a row about transcription speed](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L127). They missed [the line naming Whisper](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L106). A future test could require evidence of the requested answer type.

![Two-part README retrieval for Off Grid AI using two passages per query. Exact source lines and results follow.](../../docs/assets/v11/OGAM-paired.png)

In a [follow-up on ten other README files](README.md#what-happens-when-one-part-changes), searching the parts separately found both marked sources 154 times in 300 ordered lookups. Removing one half at a time scored 153. The follow-up used 150 pairs, each asked in both orders.

## Two-part queries

Bold cells contain all required lines. The numbers are README line numbers. Six queries require two lines. Two queries can be answered from one line.

| Two-part query | Required lines | Whole | Separate | Remove one half |
|---|---:|---:|---:|---:|
| Which speech engine talks back in Pro? Which engine transcribes my voice locally? | [56](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L56), [106](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L106) | 56, 127 | 56, 127 | 56, 127 |
| Where does the app store a remote server key? Where does it store the embeddings for uploaded project files? | [96](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L96), [100](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L100) | 100, 212 | **96, 100** | **96, 100** |
| Which framework tests DownloadManager on Android? Which framework tests DownloadManager on iOS? | [177](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L177), [178](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L178) | 178, 181 | **177, 178** | **177, 178** |
| What is the mid-range CPU text generation rate? How long does mid-range CPU image generation take? | [122](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L122), [125](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L125) | **122, 125** | **122, 125** | **122, 125** |
| Which command cleans the Android build? Which command installs pods for iOS? | [155](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L155), [159](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L159) | **159, 155** | **155, 159** | **155, 159** |
| Can I attach CSV files directly to a conversation? Which embedding model indexes project documents? | [108](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L108), [100](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L100) | **100, 108** | **108, 100** | **108, 100** |
| Which devices share chats through Personal Mesh? Does that sync require a relay? | [59](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L59) | **59, 26** | **59, 225** | **59, 26** |
| What Android SDK is required for a source build? What version of Xcode is required for iOS? | [163](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L163) | **163, 17** | **163, 158** | **163, 145** |

## Single questions

On eight single questions the comment and table keys used 14 extra indexed vectors. The iOS dependency command moved from twelfth to sixth, still outside the first three. On this file I would try splitting two-part questions before spending memory on extra vectors.

![Single-line lookups for Off Grid AI. The rank of every target is listed below.](../../docs/assets/v11/OGAM.png)

| Question | Line | Graph | E5 | Redirect | E5 + keys | E5 first | Keys first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Where are the embeddings for a project's documents stored? | [100](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L100) | 1 | 1 | 1 | 1 | 1 | 1 |
| Which service keeps credentials for a remote language model? | [96](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L96) | 2 | 1 | 1 | 1 | 1 | 1 |
| How many downloads can be active at the same time? | [114](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L114) | 2 | 2 | 2 | 2 | 3 | 3 |
| What is the CPU text generation rate on a mid-range phone? | [122](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L122) | 1 | 1 | 1 | 1 | 1 | 1 |
| What is the mid-range CPU image generation time? | [125](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L125) | 3 | 1 | 1 | 1 | 1 | 1 |
| Which command installs the native dependencies for building on iOS? | [159](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L159) | 32 | 12 | 6 | 6 | 32 | 32 |
| What is the iOS test framework for PDF extraction? | [178](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L178) | 4 | 1 | 1 | 1 | 1 | 1 |
| How do I run all three platform test suites in one command? | [181](https://github.com/off-grid-ai/OGAM/blob/18ffdd7c41ce4bdff2618def79098b41bf800132/README.md#L181) | 1 | 1 | 1 | 1 | 1 | 1 |

These experiments evaluate the retrieval code against public Markdown on a desktop CPU. They say nothing about the performance of Off Grid AI itself. No answer model was used. The questions, measurements and scripts are public. [Methods, experimental limitations and reproduction steps](README.md)
