# Finding the sidebar and the wire protocol in two slots

[Ingra 1.1 research notes](README.md) · twinny · Source retrieval only

One query asked for both the React sidebar and the protocol between the editor and gateway. The [repository layout](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L65-L71) names the paths on consecutive lines. Whole-query E5 returned lines 71 and 66. Searching the halves separately returned 65 and 71. Each method spent one of its two slots on the same general documentation row.

I tried measuring what each half contributes. I ranked the first slot using its own similarity plus the change in similarity when I removed that half. I did the same for the second slot and chose the best distinct pair. This retrieved **65 and 66**. The second recovery separated the gateway implementation from the directory containing its Docker files.

Across eight two-part queries on this README, whole-query E5 covered **7/8**, separate searches **6/8**, and the adjusted scoring rule **8/8**. This last result is only eight examples. The same adjustment gained nothing over separate searches on [Off Grid AI](OGAM.md).

![Two-part README retrieval for twinny using two passages per query. Exact source lines and results follow.](../../docs/assets/v11/twinny-paired.png)

In a [follow-up on ten other README files](README.md#what-happens-when-one-part-changes), searching the parts separately found both marked sources 154 times in 300 ordered lookups. Removing one half at a time scored 153. The follow-up used 150 pairs, each asked in both orders.

## Two-part queries

Bold cells contain all required lines. The numbers are README line numbers. Six queries require two lines. Two queries can be answered from one line.

| Two-part query | Required lines | Whole | Separate | Remove one half |
|---|---:|---:|---:|---:|
| How does a developer pair with another computer without a relay? How does that developer share a computer with a team through the gateway? | [35](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L35), [52](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L52) | **52, 35** | **35, 52** | **35, 52** |
| Which directory implements gateway routing? Which folder packages the gateway for Docker? | [67](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L67), [69](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L69) | **69, 67** | 71, 69 | **67, 69** |
| Where does the sidebar code live? Where is the protocol connecting the editor to the gateway defined? | [65](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L65), [66](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L66) | 71, 66 | 65, 71 | **65, 66** |
| What usage information is tracked for each developer key? Which feature actually stores prompts and replies? | [51](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L51), [55](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L55) | **51, 55** | **51, 55** | **51, 55** |
| How do I attach the git diff to a chat? When is the workspace search index updated? | [21](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L21), [23](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L23) | **21, 23** | **21, 23** | **21, 23** |
| Which providers can I run directly on my machine? Which hosted providers can I use instead? | [34](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L34), [36](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L36) | **34, 36** | **34, 36** | **34, 36** |
| What shortcut starts an inline edit? Can I accept individual changes in the resulting diff? | [20](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L20) | **20, 26** | **20, 24** | **20, 24** |
| How are administrative changes audited? Is there a queue for machines sharing a GPU? | [56](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L56) | **56, 39** | **56, 35** | **56, 35** |

## Single questions

Ordinary E5 already ranked all eight single-question targets first. Adding another 12 searchable keys for Markdown structure could not improve that result. The paired test exposes a failure that the single questions missed.

![Single-line lookups for twinny. The rank of every target is listed below.](../../docs/assets/v11/twinny.png)

| Question | Line | Graph | E5 | Redirect | E5 + keys | E5 first | Keys first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Which keyboard shortcut opens inline editing? | [20](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L20) | 1 | 1 | 1 | 1 | 1 | 1 |
| When does the workspace search index refresh? | [23](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L23) | 1 | 1 | 1 | 1 | 1 | 1 |
| How can I use the GPU on a second computer without a relay? | [35](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L35) | 1 | 1 | 1 | 1 | 1 | 1 |
| Can I use different providers for chat and completion? | [39](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L39) | 3 | 1 | 1 | 1 | 1 | 1 |
| Where is the code for the React sidebar? | [65](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L65) | 1 | 1 | 1 | 1 | 1 | 1 |
| Which directory defines communication between the extension and the gateway? | [66](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L66) | 1 | 1 | 1 | 1 | 1 | 1 |
| Which folder contains the server's Docker files? | [69](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L69) | 1 | 1 | 1 | 1 | 1 | 1 |
| Where is the Kubernetes chart kept in the source tree? | [70](https://github.com/twinnydotdev/twinny/blob/7345b0b20732e4088a30dbc28ef372006d595c6c/README.md#L70) | 1 | 1 | 1 | 1 | 1 | 1 |

These experiments evaluate the retrieval code against public Markdown on a desktop CPU. They say nothing about the performance of twinny itself. No answer model was used. The questions, measurements and scripts are public. [Methods, experimental limitations and reproduction steps](README.md)
