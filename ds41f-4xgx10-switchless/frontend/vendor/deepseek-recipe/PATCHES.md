# Changes to deepseek-recipe 0.2.0

This directory is DeepSeek's published crate deepseek-recipe 0.2.0 (crates.io, MIT, LICENSE kept), built through
`[patch.crates-io]` in `../../Cargo.toml`. Each row below is a change made to it: what it does, its source (a deepseek-recipe
pull request, or this repository), the files it touches and the front-end test that covers it. When a release of
deepseek-recipe carries a change, the change goes and the release replaces this copy.

| change | source | files | test (frontend) |
|---|---|---|---|
| the decoder decodes the ids still buffered when the stream ends, so a reply cut inside a character keeps its last text and its count | deepseek-recipe PR #16 (https://github.com/deepseek-ai/deepseek-recipe/pull/16, closed upstream), ported to 0.2.0's decoder | src/stream/decoder.rs `finish`, src/stream/processor.rs after the input loop | `a_cut_inside_a_character_keeps_its_last_ids` |
| a self-closing parameter is an empty value ("" for a string, null otherwise) | deepseek-recipe PR #71 (https://github.com/deepseek-ai/deepseek-recipe/pull/71; issue #61), applied unchanged | src/stream/output_parser.rs (two branches, two labels), src/stream/processor.rs (its test) | `a_self_closing_parameter_is_an_empty_value` |
| the decoder holds ids back only while their bytes end inside a character, so a run of real U+FFFD streams as it comes and is decoded once | this repository; a StreamTokenizer method `ends_inside_a_character` (its default, None, keeps 0.2.0's rule) | src/stream/decoder.rs (the trait, its Arc forwarding, `flush`) | `a_run_of_replacement_characters_streams` |
| a tool call whose arguments do not parse is reported (`ProtocolResponse::unreadable_tool_input`), so the front end answers an error instead of a call with input {} (Anthropic's API never returns unreadable input, and its SDK throws on one) | this repository | src/response.rs (default false), src/protocol/anthropic/messages/response/schema.rs (the flag where `{}` is written) | `an_unreadable_tool_call_is_an_error` |
| a self-closing parameter with a space before "/>" is an empty value too, so the next parameter keeps its name | this repository, beside PR #71's branches | src/stream/output_parser.rs (two branches beside #71's) | `a_spaced_self_closing_parameter_keeps_the_next_one` |
