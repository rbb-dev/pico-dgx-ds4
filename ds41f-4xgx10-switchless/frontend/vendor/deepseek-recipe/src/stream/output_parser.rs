//! Incrementally recognize reasoning content, tool-call markup, JSON output,
//! and stop sequences.

use std::sync::Arc;

use deepseek_recipe_core::special_tokens::{SpecialToken, SpecialTokens, default_special_tokens};

const JSON_FENCE_OPEN_MARKERS: [&str; 2] = ["```json\n", "```\n"];

/// The stage where parsing begins in thinking mode.
#[derive(Debug, Clone, Copy)]
pub enum ThinkingInitialStage {
    /// Begin the reasoning content of a new assistant turn, discarding leading
    /// newlines.
    ReasoningStart,
    /// Continue the reasoning content of a prefix continuation, preserving
    /// leading newlines.
    ReasoningContinuation,
    /// Continue the answer content of a prefix continuation whose reasoning
    /// content has ended, preserving leading newlines.
    ContentContinuation,
}

impl ThinkingInitialStage {
    /// Return whether parsing begins in reasoning content.
    pub fn starts_in_reasoning(&self) -> bool {
        matches!(self, Self::ReasoningStart | Self::ReasoningContinuation)
    }
}

const BARE_JSON_OPEN_MARKERS: [&str; 2] = ["{", "["];
const JSON_FENCE_CLOSE_MARKER: &str = "\n```";

/// Settings for parsing inference output.
#[derive(Debug, Clone)]
pub struct ParsingOptions {
    /// Parse model-specific tool-call markup.
    pub parse_tool_calls: bool,
    /// Begin parsing inside the tool-call block that the prompt opened, as for
    /// a required tool choice. Takes precedence over
    /// [`thinking_initial_stage`](Self::thinking_initial_stage).
    pub starts_in_tool_calls: bool,
    /// Recognize JSON output: a fenced block that starts with ```` ```json ````
    /// or ```` ``` ```` and a newline, or bare JSON that starts at the first `{`
    /// or `[`. Text outside the JSON becomes one space for each source chunk it
    /// spans. This does not validate JSON syntax.
    pub parse_json_output: bool,
    /// The stage where parsing begins in thinking mode. `None` means thinking
    /// mode is off: parsing begins in answer content and discards leading
    /// newlines. `Some` also makes the stream processor report reasoning
    /// tokens.
    pub thinking_initial_stage: Option<ThinkingInitialStage>,
    /// Match stop sequences in answer content and detected JSON output.
    /// Reasoning content, tool-call markup, and the text around JSON output are
    /// excluded. The parser discards empty sequences during construction.
    pub stop_sequences: Vec<String>,
    /// Mapping used to recognize the thinking-end token and tool-call markup.
    pub special_tokens: Arc<dyn SpecialTokens>,
}

impl Default for ParsingOptions {
    fn default() -> Self {
        Self {
            parse_tool_calls: true,
            starts_in_tool_calls: false,
            parse_json_output: false,
            thinking_initial_stage: None,
            stop_sequences: Vec::new(),
            special_tokens: default_special_tokens(),
        }
    }
}

/// The origin of a chunk of model output, which decides whether the
/// special-token segments of a marker match it.
///
/// A marker such as `</think>` or `<｜DSML｜invoke name="` consists of plain
/// segments and special-token segments. Model output that spells a special
/// token with plain tokens is content, not markup, so a special-token segment
/// matches only a decoded special token. Text supplied without token
/// boundaries has no such distinction, so its markers match by spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChunkKind {
    /// Text without token boundaries, such as [`InferenceChunk::Text`]: every
    /// segment matches its spelling.
    ///
    /// [`InferenceChunk::Text`]: super::InferenceChunk::Text
    Text,
    /// Text decoded from plain tokens: only plain segments match.
    PlainTokens,
    /// The text of one decoded special token: only special-token segments
    /// match.
    SpecialToken,
}

/// An incremental parser of model output. Each segment it returns assigns an
/// [`OutputAction`] to a number of input bytes.
pub(super) struct OutputParser {
    options: ParsingOptions,
    state: State,
}

impl OutputParser {
    pub(super) fn new(mut options: ParsingOptions) -> Self {
        options
            .stop_sequences
            .retain(|sequence| !sequence.is_empty());
        let stage = if options.starts_in_tool_calls {
            Stage::ToolCalls
        } else if let Some(initial_stage) = &options.thinking_initial_stage {
            match initial_stage {
                ThinkingInitialStage::ReasoningStart => Stage::Reasoning {
                    strips_leading_newlines: true,
                },
                ThinkingInitialStage::ReasoningContinuation => Stage::Reasoning {
                    strips_leading_newlines: false,
                },
                ThinkingInitialStage::ContentContinuation => Stage::Content {
                    strips_leading_newlines: false,
                },
            }
        } else {
            Stage::Content {
                strips_leading_newlines: true,
            }
        };
        let state = State::new(stage, &options);
        Self { options, state }
    }

    /// Parse the next source chunk, retaining a partial marker match for later
    /// input. `kind` decides whether the special-token segments of a marker
    /// match the chunk.
    pub(super) fn feed(&mut self, content: &str, kind: ChunkKind) -> Vec<OutputActionSegment> {
        self.state.feed(content, kind, &self.options)
    }

    /// Return one segment for the bytes still buffered at the end of input,
    /// with the current stage's action for unmatched text.
    pub(super) fn finish(self) -> Vec<OutputActionSegment> {
        self.state.finish().1
    }
}

/// The kind of unexpected output that an [`OutputAction::SkipInvalid`] segment
/// skips.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum InvalidTokenKind {
    /// A thinking-end token outside reasoning content.
    ExtraEndOfThinking,
    /// Output after a stop sequence or the end of the tool-call block.
    ContentAfterFinished,
}

/// A label that the parser writes into tool call arguments while it turns
/// DSML parameters into a JSON object.
///
/// The variants that write equal text, `StringOpen` and `StringClose`, remain
/// distinct actions. The stream processor merges adjacent segments with equal
/// actions and writes a label once per segment, so an empty string value needs
/// two distinct actions to produce both of its quotes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum ArgumentsLabel {
    /// `{"` before the first argument name.
    ObjectOpen,
    /// `, "` before each later argument name.
    ArgumentSeparator,
    /// `": ` between an argument name and its value.
    KeyValueSeparator,
    /// `"` before a string value.
    StringOpen,
    /// `"` after a string value.
    StringClose,
    /// `""` for a self-closing parameter with a string value.
    EmptyString,
    /// `null` for a self-closing or empty parameter without a string value.
    NullValue,
}

impl ArgumentsLabel {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::ObjectOpen => "{\"",
            Self::ArgumentSeparator => ", \"",
            Self::KeyValueSeparator => "\": ",
            Self::StringOpen | Self::StringClose => "\"",
            Self::EmptyString => "\"\"",
            Self::NullValue => "null",
        }
    }
}

/// The text that ends the arguments of a tool call whose markup cannot be
/// read, where a value is due after `"name": `. `!` is no JSON value, and the
/// object closes in the same piece, so a reader that completes partial JSON
/// fails on it too instead of dropping the dangling name.
const UNREADABLE_VALUE: &str = "!}";
/// The same where an argument name is due, before the first argument.
const UNREADABLE_FIRST_ARGUMENT: &str = "{\"\": !}";
/// The same where an argument name is due, after an argument.
const UNREADABLE_NEXT_ARGUMENT: &str = ", \"\": !}";
/// The same inside an argument name: the name's string closes, then `!`.
const UNREADABLE_NAME: &str = "\": !}";

/// What the stream processor does with the bytes of one segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum OutputAction {
    /// Emit the bytes as answer content.
    Content,
    /// Emit one space for the bytes of each source chunk, for text around JSON
    /// output.
    ToSpace,
    /// Skip markup that the parser consumed.
    Skip,
    /// Skip unexpected output of the given kind.
    SkipInvalid { kind: InvalidTokenKind },
    /// Record the bytes as the matched stop sequence.
    StopSequence,
    /// An `invoke` tag opened a tool call.
    ToolCallBegin,
    /// Append the bytes to the tool name.
    ToolName,
    /// The tool name is complete.
    ToolNameEnd,
    /// Write a label into the tool call arguments, once per segment.
    LabelToolCallArguments(ArgumentsLabel),
    /// Write the bytes into the tool call arguments, escaped as JSON string
    /// content when `is_string_value` is set.
    ToolCallArgumentsText { is_string_value: bool },
    /// Close the tool call arguments with `closing_text`, once per segment.
    ToolCallArgumentsEnd { closing_text: &'static str },
    /// Emit the bytes as reasoning content.
    Reasoning,
    /// Emit a label as answer content, once per segment, such as the `{` that
    /// starts bare JSON output.
    Label(&'static str),
}

/// An action and the number of input bytes it applies to.
#[derive(Debug, Clone)]
pub(super) struct OutputActionSegment {
    pub(super) action: OutputAction,
    pub(super) byte_len: usize,
}

impl OutputActionSegment {
    pub(super) fn new(action: OutputAction, byte_len: usize) -> Self {
        Self { action, byte_len }
    }
}

#[derive(Debug, Clone, Copy)]
enum Stage {
    /// Answer content. `strips_leading_newlines` registers a branch that
    /// discards newlines before the first other byte.
    Content { strips_leading_newlines: bool },
    /// Inside JSON output.
    Json,
    /// After the closing fence of JSON output.
    AfterJson,
    /// Inside the tool-call block, between `invoke` tags.
    ToolCalls,
    /// The tool name inside an `invoke` tag, before its closing quote.
    ToolName,
    /// Inside an `invoke` tag, before a `parameter` tag or the closing tag.
    /// `is_first_argument` holds until the first argument is written.
    ToolCallArguments { is_first_argument: bool },
    /// A closing tag inside an `invoke` tag after its DSML token, before
    /// `invoke>`. `is_first_argument` as in `ToolCallArguments`.
    ToolCallInvokeEnd { is_first_argument: bool },
    /// A tag inside an `invoke` tag after its DSML token, before
    /// `parameter name="`. `is_first_argument` as in `ToolCallArguments`.
    ToolCallParameterTag { is_first_argument: bool },
    /// The argument name of a `parameter` tag, up to `" string="`.
    ToolCallArgumentName,
    /// The `true"` or `false"` that ends the `string` attribute of a
    /// `parameter` tag.
    ToolCallArgumentStringAttribute,
    /// The end of a `parameter` tag after its `string` attribute: whitespace,
    /// then `>` or `/>`. `is_self_closing` is set once the `/` is read.
    ToolCallArgumentTagEnd {
        is_string_value: bool,
        is_self_closing: bool,
    },
    /// The value of a `parameter` tag.
    ToolCallArgumentValue { is_string_value: bool },
    /// Reasoning content. See [`Stage::Content`] for `strips_leading_newlines`.
    Reasoning { strips_leading_newlines: bool },
    /// After a stop sequence or the end of the tool-call block.
    Finished,
}

#[derive(Debug)]
struct MatchBranch {
    state: MatchState,
    next_stage: Stage,
    action_on_matched: ActionOnMatched,
}

#[derive(Debug)]
struct MatchBranches(Vec<MatchBranch>);

impl MatchBranches {
    fn new() -> Self {
        Self(Vec::new())
    }
    /// Register a branch with any match pattern.
    fn add_branch(
        &mut self,
        pattern: MatchPattern,
        next_stage: Stage,
        action_on_matched: ActionOnMatched,
    ) {
        self.0.push(MatchBranch {
            state: pattern.new_state(),
            next_stage,
            action_on_matched,
        });
    }
    /// Register a marker given as text; every byte is a plain segment.
    fn add_literal_branch<T: ToString + ?Sized>(
        &mut self,
        marker: &T,
        next_stage: Stage,
        action_on_matched: ActionOnMatched,
    ) {
        self.add_branch(
            MatchPattern::Marker(plain_pattern(&marker.to_string())),
            next_stage,
            action_on_matched,
        );
    }
    /// Register a marker given as plain and special-token segments.
    fn add_segmented_branch(
        &mut self,
        marker: &[Segment<'_>],
        next_stage: Stage,
        action_on_matched: ActionOnMatched,
    ) {
        self.add_branch(
            MatchPattern::Marker(pattern(marker)),
            next_stage,
            action_on_matched,
        );
    }
    /// Register one branch per marker in `markers`, each given as text.
    fn add_literal_branches<T: ToString>(
        &mut self,
        markers: &[T],
        next_stage: Stage,
        action_on_matched: ActionOnMatched,
    ) {
        markers
            .iter()
            .for_each(|marker| self.add_literal_branch(marker, next_stage, action_on_matched));
    }
    /// Register the opening marker of the tool-call block, which newlines
    /// can precede.
    fn add_tool_calls_open_branch(&mut self, dsml_open_marker: &[Segment<'_>]) {
        self.add_branch(
            MatchPattern::NewlinesAndMarker(pattern(dsml_open_marker)),
            Stage::ToolCalls,
            ActionOnMatched::Skip,
        );
    }
}

/// One part of a marker: template text, or the spelling of a special token.
#[derive(Debug, Clone, Copy)]
enum Segment<'a> {
    Plain(&'a str),
    Special(&'a str),
}

/// A marker as the matcher compares it: each byte with whether it belongs to a
/// special-token segment.
type Pattern = Vec<(u8, bool)>;

fn pattern(segments: &[Segment<'_>]) -> Pattern {
    segments
        .iter()
        .flat_map(|segment| {
            let (text, is_special) = match segment {
                Segment::Plain(text) => (*text, false),
                Segment::Special(text) => (*text, true),
            };
            text.bytes().map(move |byte| (byte, is_special))
        })
        .collect()
}

fn plain_pattern(text: &str) -> Pattern {
    pattern(&[Segment::Plain(text)])
}

/// Return whether `byte` from a chunk of `kind` matches one byte of a pattern.
fn unit_matches((pattern_byte, is_special): (u8, bool), byte: u8, kind: ChunkKind) -> bool {
    pattern_byte == byte
        && match kind {
            ChunkKind::Text => true,
            ChunkKind::PlainTokens => !is_special,
            ChunkKind::SpecialToken => is_special,
        }
}

#[derive(Debug)]
struct State {
    stage: Stage,
    /// The markers of this stage, in priority order: when several branches
    /// match at the same byte, the first one registered wins.
    match_branches: MatchBranches,
    action_on_unmatched: ActionOnUnmatched,
    /// Number of fed bytes not yet assigned to a segment.
    buffered_len: usize,
}

type ActionOnMatched = OutputAction;
type ActionOnUnmatched = OutputAction;

impl State {
    fn new(stage: Stage, options: &ParsingOptions) -> Self {
        let dsml = options.special_tokens.token(SpecialToken::Dsml);
        let dsml_open_marker = [Segment::Plain("<"), Segment::Special(dsml)];
        let dsml_close_marker = [Segment::Plain("</"), Segment::Special(dsml)];
        let tool_calls_close_markers = [
            [
                Segment::Plain("</"),
                Segment::Special(dsml),
                Segment::Plain("tool_calls>"),
            ],
            [
                Segment::Plain("</"),
                Segment::Special(dsml),
                Segment::Plain(" calls>"),
            ],
        ];
        let thinking_end_marker = [Segment::Special(
            options.special_tokens.token(SpecialToken::ThinkingEnd),
        )];

        let mut match_branches = MatchBranches::new();
        let mut add_stop_sequence_branches = || {
            match_branches.add_literal_branches(
                &options.stop_sequences,
                Stage::Finished,
                ActionOnMatched::StopSequence,
            );
        };
        let action_on_unmatched = match stage {
            Stage::Content {
                strips_leading_newlines,
            } => {
                if options.parse_json_output {
                    match_branches.add_literal_branches(
                        &JSON_FENCE_OPEN_MARKERS,
                        Stage::Json,
                        ActionOnMatched::Skip,
                    );
                    for marker in BARE_JSON_OPEN_MARKERS {
                        match_branches.add_literal_branch(
                            marker,
                            Stage::Json,
                            ActionOnMatched::Label(marker),
                        );
                    }
                } else {
                    add_stop_sequence_branches();
                }
                if options.parse_tool_calls {
                    match_branches.add_tool_calls_open_branch(&dsml_open_marker);
                }
                if strips_leading_newlines {
                    match_branches.add_branch(
                        MatchPattern::LeadingNewline,
                        Stage::Content {
                            strips_leading_newlines: true,
                        },
                        ActionOnMatched::Skip,
                    );
                }
                match_branches.add_segmented_branch(
                    &thinking_end_marker,
                    Stage::Content {
                        strips_leading_newlines: false,
                    },
                    ActionOnMatched::SkipInvalid {
                        kind: InvalidTokenKind::ExtraEndOfThinking,
                    },
                );
                if options.parse_json_output {
                    ActionOnUnmatched::ToSpace
                } else {
                    ActionOnUnmatched::Content
                }
            }
            Stage::Json => {
                add_stop_sequence_branches();
                match_branches.add_literal_branch(
                    JSON_FENCE_CLOSE_MARKER,
                    Stage::AfterJson,
                    ActionOnMatched::Skip,
                );
                ActionOnUnmatched::Content
            }
            Stage::AfterJson => {
                if options.parse_tool_calls {
                    match_branches.add_tool_calls_open_branch(&dsml_open_marker);
                }
                ActionOnUnmatched::ToSpace
            }
            Stage::ToolCalls => {
                match_branches.add_literal_branch(
                    "invoke name=\"",
                    Stage::ToolName,
                    ActionOnMatched::ToolCallBegin,
                );
                for marker in &tool_calls_close_markers {
                    match_branches.add_segmented_branch(
                        marker,
                        Stage::Finished,
                        ActionOnMatched::Skip,
                    );
                }
                ActionOnUnmatched::Skip
            }
            Stage::ToolName => {
                match_branches.add_literal_branch(
                    "\"",
                    Stage::ToolCallArguments {
                        is_first_argument: true,
                    },
                    ActionOnMatched::ToolNameEnd,
                );
                ActionOnUnmatched::ToolName
            }
            Stage::ToolCallArguments { is_first_argument } => {
                match_branches.add_segmented_branch(
                    &dsml_open_marker,
                    Stage::ToolCallParameterTag { is_first_argument },
                    ActionOnMatched::Skip,
                );
                match_branches.add_segmented_branch(
                    &dsml_close_marker,
                    Stage::ToolCallInvokeEnd { is_first_argument },
                    ActionOnMatched::Skip,
                );
                ActionOnUnmatched::Skip
            }
            Stage::ToolCallInvokeEnd { is_first_argument } => {
                match_branches.add_literal_branch(
                    "invoke>",
                    Stage::ToolCalls,
                    ActionOnMatched::ToolCallArgumentsEnd {
                        closing_text: if is_first_argument { "{}" } else { "}" },
                    },
                );
                // Any other closing tag here (a `parameter` closer with no
                // parameter open) cannot be read. Taken as the invoke's end,
                // it dropped the parameters after it from arguments that
                // still parse; DeepSeek's reference raises "Parameter format
                // error" on it.
                match_branches.add_branch(
                    MatchPattern::LeadingOtherThan {
                        patterns: vec![plain_pattern("invoke>")],
                        skips_whitespace: true,
                    },
                    Stage::ToolCalls,
                    ActionOnMatched::ToolCallArgumentsEnd {
                        closing_text: if is_first_argument {
                            UNREADABLE_FIRST_ARGUMENT
                        } else {
                            UNREADABLE_NEXT_ARGUMENT
                        },
                    },
                );
                ActionOnUnmatched::Skip
            }
            Stage::ToolCallParameterTag { is_first_argument } => {
                match_branches.add_literal_branch(
                    "parameter name=\"",
                    Stage::ToolCallArgumentName,
                    if is_first_argument {
                        ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::ObjectOpen)
                    } else {
                        ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::ArgumentSeparator)
                    },
                );
                // A tag that ends, or is followed by another, before
                // `parameter name="` (a value written as an attribute, an
                // `invoke` tag before this one's closing tag) cannot be read.
                // Skipped, its parameter would be missing from arguments that
                // still parse, so the call ends as arguments that do not.
                match_branches.add_literal_branches(
                    &[">", "<"],
                    Stage::ToolCalls,
                    ActionOnMatched::ToolCallArgumentsEnd {
                        closing_text: if is_first_argument {
                            UNREADABLE_FIRST_ARGUMENT
                        } else {
                            UNREADABLE_NEXT_ARGUMENT
                        },
                    },
                );
                ActionOnUnmatched::Skip
            }
            Stage::ToolCallArgumentName => {
                // The name runs up to the literal `" string="`, as DeepSeek's
                // reference reads it (`name="(.*?)" string="(true|false)">`),
                // so a quote in a name is part of it; the name is written as
                // JSON string content, as the reference writes `to_json(key)`.
                match_branches.add_literal_branch(
                    "\" string=\"",
                    Stage::ToolCallArgumentStringAttribute,
                    ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::KeyValueSeparator),
                );
                // A tag that meets another before `" string="` cannot be read.
                // Without an exit here the name runs on through the next tags.
                for marker in [&dsml_open_marker[..], &dsml_close_marker[..]] {
                    match_branches.add_segmented_branch(
                        marker,
                        Stage::ToolCalls,
                        ActionOnMatched::ToolCallArgumentsEnd {
                            closing_text: UNREADABLE_NAME,
                        },
                    );
                }
                ActionOnUnmatched::ToolCallArgumentsText {
                    is_string_value: true,
                }
            }
            Stage::ToolCallArgumentStringAttribute => {
                let flags = [("true\"", true), ("false\"", false)];
                for (marker, is_string_value) in flags {
                    match_branches.add_literal_branch(
                        marker,
                        Stage::ToolCallArgumentTagEnd {
                            is_string_value,
                            is_self_closing: false,
                        },
                        ActionOnMatched::Skip,
                    );
                }
                // Anything else after `" string="` cannot be read. The
                // reference's pattern would look further for a later
                // `" string="`, reading the first as part of the name, which
                // a streaming reader cannot do; the call ends as unreadable
                // rather than with a name cut short.
                match_branches.add_branch(
                    MatchPattern::LeadingOtherThan {
                        patterns: flags.iter().map(|(marker, _)| plain_pattern(marker)).collect(),
                        skips_whitespace: false,
                    },
                    Stage::ToolCalls,
                    ActionOnMatched::ToolCallArgumentsEnd {
                        closing_text: UNREADABLE_VALUE,
                    },
                );
                ActionOnUnmatched::Skip
            }
            Stage::ToolCallArgumentTagEnd {
                is_string_value,
                is_self_closing,
            } => {
                // A self-closing parameter carries no content: "" for a string,
                // null otherwise, because JSON has no empty non-string value.
                let (next_stage, action) = match (is_self_closing, is_string_value) {
                    (false, true) => (
                        Stage::ToolCallArgumentValue {
                            is_string_value: true,
                        },
                        ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::StringOpen),
                    ),
                    (false, false) => (
                        Stage::ToolCallArgumentValue {
                            is_string_value: false,
                        },
                        ActionOnMatched::Skip,
                    ),
                    (true, true) => (
                        Stage::ToolCallArguments {
                            is_first_argument: false,
                        },
                        ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::EmptyString),
                    ),
                    (true, false) => (
                        Stage::ToolCallArguments {
                            is_first_argument: false,
                        },
                        ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::NullValue),
                    ),
                };
                match_branches.add_literal_branch(">", next_stage, action);
                if !is_self_closing {
                    match_branches.add_literal_branch(
                        "/",
                        Stage::ToolCallArgumentTagEnd {
                            is_string_value,
                            is_self_closing: true,
                        },
                        ActionOnMatched::Skip,
                    );
                }
                // Whitespace is skipped; any other character means the tag
                // cannot be read.
                match_branches.add_branch(
                    MatchPattern::NonWhitespaceCharacter,
                    Stage::ToolCalls,
                    ActionOnMatched::ToolCallArgumentsEnd {
                        closing_text: UNREADABLE_VALUE,
                    },
                );
                ActionOnUnmatched::Skip
            }
            Stage::ToolCallArgumentValue { is_string_value } => {
                // An empty non-string value is null: without this branch the
                // arguments keep `"name": ` with no value and are not JSON.
                if !is_string_value {
                    match_branches.add_branch(
                        MatchPattern::LeadingMarker(pattern(&dsml_close_marker)),
                        Stage::ToolCallArguments {
                            is_first_argument: false,
                        },
                        ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::NullValue),
                    );
                }
                match_branches.add_segmented_branch(
                    &dsml_close_marker,
                    Stage::ToolCallArguments {
                        is_first_argument: false,
                    },
                    if is_string_value {
                        ActionOnMatched::LabelToolCallArguments(ArgumentsLabel::StringClose)
                    } else {
                        ActionOnMatched::Skip
                    },
                );
                ActionOnUnmatched::ToolCallArgumentsText { is_string_value }
            }
            Stage::Reasoning {
                strips_leading_newlines,
            } => {
                if options.parse_tool_calls {
                    match_branches.add_tool_calls_open_branch(&dsml_open_marker);
                }
                if strips_leading_newlines {
                    match_branches.add_branch(
                        MatchPattern::LeadingNewline,
                        Stage::Reasoning {
                            strips_leading_newlines,
                        },
                        ActionOnMatched::Skip,
                    );
                }
                match_branches.add_branch(
                    MatchPattern::NewlinesAndMarker(pattern(&thinking_end_marker)),
                    Stage::Content {
                        strips_leading_newlines: true,
                    },
                    ActionOnMatched::Skip,
                );
                ActionOnUnmatched::Reasoning
            }
            Stage::Finished => ActionOnUnmatched::SkipInvalid {
                kind: InvalidTokenKind::ContentAfterFinished,
            },
        };
        Self {
            stage,
            match_branches,
            action_on_unmatched,
            buffered_len: 0,
        }
    }

    fn feed(
        &mut self,
        content: &str,
        kind: ChunkKind,
        options: &ParsingOptions,
    ) -> Vec<OutputActionSegment> {
        let mut output_actions = Vec::new();
        for byte in content.bytes() {
            self.buffered_len += 1;
            let mut matched_branch = None;
            for branch in self.match_branches.0.iter_mut() {
                if branch.state.feed(byte, kind) {
                    matched_branch = Some((
                        branch.state.matching_len(),
                        branch.next_stage,
                        branch.action_on_matched,
                    ));
                    break;
                }
            }
            if let Some((matching_len, next_stage, action_on_matched)) = matched_branch {
                if matching_len < self.buffered_len {
                    output_actions.push(OutputActionSegment::new(
                        self.action_on_unmatched,
                        self.buffered_len - matching_len,
                    ));
                }
                if matching_len > 0 {
                    output_actions.push(OutputActionSegment::new(action_on_matched, matching_len));
                }
                *self = State::new(next_stage, options);
            }
        }
        let matching_len = self
            .match_branches
            .0
            .iter()
            .map(|branch| branch.state.matching_len())
            .max()
            .unwrap_or(0);
        if matching_len < self.buffered_len {
            output_actions.push(OutputActionSegment::new(
                self.action_on_unmatched,
                self.buffered_len - matching_len,
            ));
            self.buffered_len = matching_len;
        }
        output_actions
    }

    fn finish(self) -> (Stage, Vec<OutputActionSegment>) {
        let mut output_actions = Vec::new();
        if self.buffered_len > 0 {
            output_actions.push(OutputActionSegment::new(
                self.action_on_unmatched,
                self.buffered_len,
            ));
        }

        (self.stage, output_actions)
    }
}

enum MatchPattern {
    /// A marker.
    Marker(Pattern),
    /// A marker that any number of newlines can precede; the newlines belong
    /// to the match.
    NewlinesAndMarker(Pattern),
    /// A newline as the first byte of the stage.
    LeadingNewline,
    /// A marker as the first bytes of the stage.
    LeadingMarker(Pattern),
    /// One character that is not ASCII whitespace, matched whole so that a
    /// segment never ends inside a character.
    NonWhitespaceCharacter,
    /// The first character at which the stage's bytes stop being a prefix of
    /// every one of `patterns`, after ASCII whitespace when
    /// `skips_whitespace` is set: every byte of the stage belongs to the
    /// match, and the character is matched whole. Registered after the
    /// patterns' own branches, it matches whatever starts the stage but them.
    LeadingOtherThan {
        patterns: Vec<Pattern>,
        skips_whitespace: bool,
    },
}

impl MatchPattern {
    fn new_state(self) -> MatchState {
        match self {
            Self::Marker(pattern) => {
                let kmp_table = kmp_table(&pattern);
                MatchState::Marker {
                    pattern,
                    kmp_table,
                    matched_len: 0,
                }
            }
            Self::NewlinesAndMarker(pattern) => {
                let kmp_table = kmp_table(&pattern);
                MatchState::NewlinesAndMarker {
                    pattern,
                    kmp_table,
                    matched_len: 0,
                    newline_count: 0,
                }
            }
            Self::LeadingNewline => MatchState::LeadingNewline {
                is_first_byte: true,
                matched: false,
            },
            Self::LeadingMarker(pattern) => MatchState::LeadingMarker {
                pattern,
                matched_len: 0,
                failed: false,
            },
            Self::NonWhitespaceCharacter => MatchState::NonWhitespaceCharacter {
                char_len: 0,
                matched_len: 0,
            },
            Self::LeadingOtherThan {
                patterns,
                skips_whitespace,
            } => MatchState::LeadingOtherThan {
                alive: vec![true; patterns.len()],
                patterns,
                skips_whitespace,
                prefix_len: 0,
                matched_len: 0,
                char_len: 0,
            },
        }
    }
}

type KmpTable = Vec<usize>;

fn kmp_table<T: PartialEq>(pattern: &[T]) -> KmpTable {
    let mut table = vec![0; pattern.len()];
    let mut len = 0;
    let mut i = 1;
    while i < pattern.len() {
        if pattern[i] == pattern[len] {
            len += 1;
            table[i] = len;
            i += 1;
        } else if len != 0 {
            len = table[len - 1];
        } else {
            table[i] = 0;
            i += 1;
        }
    }
    table
}

#[derive(Debug)]
enum MatchState {
    Marker {
        pattern: Pattern,
        kmp_table: KmpTable,
        matched_len: usize,
    },
    NewlinesAndMarker {
        pattern: Pattern,
        kmp_table: KmpTable,
        matched_len: usize,
        newline_count: usize,
    },
    LeadingNewline {
        is_first_byte: bool,
        matched: bool,
    },
    LeadingMarker {
        pattern: Pattern,
        matched_len: usize,
        failed: bool,
    },
    NonWhitespaceCharacter {
        char_len: usize,
        matched_len: usize,
    },
    LeadingOtherThan {
        patterns: Vec<Pattern>,
        /// Whether each pattern still matches the bytes after the
        /// whitespace.
        alive: Vec<bool>,
        skips_whitespace: bool,
        /// The bytes after the whitespace, a prefix of an alive pattern.
        prefix_len: usize,
        /// Every byte of the stage read so far.
        matched_len: usize,
        /// The bytes still to come of a character that left every pattern,
        /// set from its first byte; 0 while a pattern is alive.
        char_len: usize,
    },
}

/// Advance a KMP match of `pattern` by one byte of a chunk of `kind`.
///
/// The failure table compares pattern bytes together with their special-token
/// flag, while a byte of a [`ChunkKind::Text`] chunk matches a pattern byte
/// regardless of the flag. The markers of this parser have no border whose
/// flags differ from the pattern start, so the table stays valid for text
/// chunks.
fn kmp_next(
    pattern: &[(u8, bool)],
    kmp_table: &[usize],
    mut matched_len: usize,
    byte: u8,
    kind: ChunkKind,
) -> usize {
    let matches = |matched_len: usize| {
        pattern
            .get(matched_len)
            .is_some_and(|&unit| unit_matches(unit, byte, kind))
    };
    while matched_len > 0 && !matches(matched_len) {
        matched_len = kmp_table[matched_len - 1];
    }
    if matches(matched_len) {
        matched_len += 1;
    }
    matched_len
}

impl MatchState {
    fn feed(&mut self, byte: u8, kind: ChunkKind) -> bool {
        match self {
            MatchState::Marker {
                pattern,
                kmp_table,
                matched_len,
            } => {
                *matched_len = kmp_next(pattern, kmp_table, *matched_len, byte, kind);
                *matched_len == pattern.len()
            }
            MatchState::NewlinesAndMarker {
                pattern,
                kmp_table,
                matched_len,
                newline_count,
            } => {
                if *matched_len == 0 && byte == b'\n' {
                    *newline_count += 1;
                } else {
                    let next = kmp_next(pattern, kmp_table, *matched_len, byte, kind);
                    if next <= *matched_len {
                        *newline_count = 0
                    }
                    *matched_len = next;
                }
                *matched_len == pattern.len()
            }
            MatchState::LeadingNewline {
                is_first_byte,
                matched,
            } => {
                if *is_first_byte {
                    *matched = byte == b'\n';
                }
                *is_first_byte = false;
                *matched
            }
            MatchState::LeadingMarker {
                pattern,
                matched_len,
                failed,
            } => {
                if !*failed {
                    if pattern
                        .get(*matched_len)
                        .is_some_and(|&unit| unit_matches(unit, byte, kind))
                    {
                        *matched_len += 1;
                    } else {
                        *failed = true;
                        *matched_len = 0;
                    }
                }
                !*failed && *matched_len == pattern.len()
            }
            MatchState::NonWhitespaceCharacter {
                char_len,
                matched_len,
            } => {
                if *matched_len == 0 {
                    if byte.is_ascii_whitespace() {
                        return false;
                    }
                    // The length of a UTF-8 character from its first byte.
                    *char_len = (byte.leading_ones() as usize).max(1);
                }
                *matched_len += 1;
                *matched_len == *char_len
            }
            MatchState::LeadingOtherThan {
                patterns,
                alive,
                skips_whitespace,
                prefix_len,
                matched_len,
                char_len,
            } => {
                *matched_len += 1;
                if *char_len > 0 {
                    // Completing the character that left every pattern; it
                    // started after `char_len` was set from its first byte.
                    *char_len -= 1;
                    return *char_len == 0;
                }
                if *prefix_len == 0 && *skips_whitespace && byte.is_ascii_whitespace() {
                    return false;
                }
                let mut any_alive = false;
                for (pattern, alive) in patterns.iter().zip(alive.iter_mut()) {
                    *alive = *alive
                        && pattern
                            .get(*prefix_len)
                            .is_some_and(|&unit| unit_matches(unit, byte, kind));
                    any_alive |= *alive;
                }
                if any_alive {
                    *prefix_len += 1;
                    return false;
                }
                // The length of a UTF-8 character from its first byte; the
                // bytes still to come.
                *char_len = (byte.leading_ones() as usize).max(1) - 1;
                *char_len == 0
            }
        }
    }
    fn matching_len(&self) -> usize {
        match self {
            MatchState::Marker { matched_len, .. } => *matched_len,
            MatchState::NewlinesAndMarker {
                matched_len,
                newline_count,
                ..
            } => *matched_len + *newline_count,
            MatchState::LeadingNewline { matched, .. } => {
                if *matched {
                    1
                } else {
                    0
                }
            }
            MatchState::LeadingMarker { matched_len, .. }
            | MatchState::NonWhitespaceCharacter { matched_len, .. }
            | MatchState::LeadingOtherThan { matched_len, .. } => *matched_len,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use deepseek_recipe_core::special_tokens::SpecialTokensMap;

    use super::*;

    fn custom_options() -> ParsingOptions {
        ParsingOptions {
            thinking_initial_stage: Some(ThinkingInitialStage::ReasoningStart),
            special_tokens: Arc::new(SpecialTokensMap {
                thinking_end: "<\\end>".to_string(),
                dsml: "!DSML!".to_string(),
                ..SpecialTokensMap::default()
            }),
            ..ParsingOptions::default()
        }
    }

    fn actions(options: ParsingOptions, text: &str) -> Vec<OutputAction> {
        let mut parser = OutputParser::new(options);
        parser
            .feed(text, ChunkKind::Text)
            .into_iter()
            .map(|segment| segment.action)
            .collect()
    }

    #[test]
    fn custom_reasoning_end_label_ends_reasoning() {
        let actions = actions(custom_options(), "reasoning<\\end>answer");
        assert!(actions.contains(&OutputAction::Reasoning));
        assert!(actions.contains(&OutputAction::Content));
        assert!(!actions.contains(&OutputAction::SkipInvalid {
            kind: InvalidTokenKind::ExtraEndOfThinking
        }));
    }

    #[test]
    fn default_reasoning_end_label_is_not_recognized_after_override() {
        let actions = actions(custom_options(), "</think>answer");
        assert!(actions.contains(&OutputAction::Reasoning));
        assert!(!actions.contains(&OutputAction::Content));
    }

    #[test]
    fn custom_dsml_label_enters_tool_call_parsing() {
        let actions = actions(custom_options(), "<!DSML!invoke name=\"f\"");
        assert!(actions.contains(&OutputAction::ToolCallBegin));
    }

    #[test]
    fn default_dsml_label_is_not_recognized_after_override() {
        let actions = actions(custom_options(), "<｜DSML｜invoke name=\"f\"");
        assert!(!actions.contains(&OutputAction::ToolCallBegin));
    }
}
