// Why a request ends before it runs, and which DONE reason says it (host only; tested by tests/refusal_test.cpp). The reason tells the
// front-end what the client may do: kRefused and kTooLong never run as sent (the client changes the request: an HTTP 400), kUnavailable
// may run later (503), kError is a failure (500). None of them ran: no DoneTail. A connection older than fe::kVersionRefuse reads kError for each (frames.h done_reason).
//
// PICO_OLD_RULES (never defined by the engine) builds the checks with kError for every refusal.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../common/frontend_protocol.h"

namespace refusal {

// A DONE reason and its text; `text` empty: nothing stops the request
struct Why {
  uint32_t reason = fe::kStop;
  std::string text;
  bool stops() const { return !text.empty(); }
};

inline Why refused(uint32_t reason, std::string text) {
#ifdef PICO_OLD_RULES
  reason = fe::kError;
#endif
  return Why{reason, std::move(text)};
}

// What start() checks of a request before anything is done for it
struct Ask {
  const std::vector<int32_t>& prompt;
  const std::vector<fe::ImageSpan>& spans;
  int ctx_limit;  // the longest context a request may use now (the start window, at most 1,048,576 with extend off)
  uint64_t session_id;
  uint32_t max_new_tokens;
  size_t n_stop;
  size_t max_stop;
  float temperature;
  float top_p;
  int32_t vocab;
};

// A sampled token outside the vocabulary [0, vocab) (the sampler's argmax of a row whose every logit is NaN or -inf keeps its start,
// INT_MAX: a numerical fault upstream). The request ends at that row with kError and this text; the token is never sent and its
// conversation is not kept (its state is what gave the NaNs). Host only: the device is not changed (the step queued behind it may
// still stop the engine at its embedding's range check; no wrong token reaches a client first). A token in range: no Why.
inline Why sample_end(int32_t token, int32_t vocab) {
  if (token >= 0 && token < vocab) return Why{};
  return Why{fe::kError, "the engine could not sample a token: the row had no token in the vocabulary (non-finite logits)"};
}

// The temperature the engine samples a request at: greedy at 0, else at least kRefMinTemperature, as DeepSeek's reference sampler
// (deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py:1291-1293: `if temperature == 0: return logits.argmax`, then
// `logits / max(temperature, 1e-5)`). The sampler, the certified head and the drafter all divide by this one value: below 1e-5 the
// sampler's 1 / T overflowed (1e-38: every logit above 3.4 became +inf, the lowest such id won, the logprobs were NaN). Every
// T >= 1e-5 is passed as it is. (T < 0 and NaN are refused before: check_start.)
constexpr float kRefMinTemperature = 1e-5f;
inline float temperature_floor(float t) { return t > 0.f && t < kRefMinTemperature ? kRefMinTemperature : t; }

// Image rows sent as rows (kFlagImages, bf16): a value that is not finite (exponent all ones: inf or NaN) would make every position
// after it NaN through attention, then the router's and the sampler's ids out of range. Refused (kRefused), checked when the frame is
// read (the Io thread), before anything runs. Rows made by the engine's own encoder (kFlagPixels) are not these.
inline Why rows_refused(const uint16_t* bf16, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if ((bf16[i] & 0x7F80u) == 0x7F80u) return refused(fe::kRefused, "an image row holds a value that is not finite (inf or NaN)");
  return Why{};
}

// The name a DONE reason has in the server's log lines (the run's ends, a request's closing line)
inline const char* reason_name(uint32_t reason) {
  switch (reason) {
    case fe::kStop: return "stop";
    case fe::kLength: return "length";
    case fe::kCancelled: return "cancelled";
    case fe::kContext: return "context";
    case fe::kError: return "error";
    case fe::kTooLarge: return "too large";
    case fe::kPrefixGone: return "prefix gone";
    case fe::kRefused: return "refused";
    case fe::kTooLong: return "too long";
    case fe::kUnavailable: return "unavailable";
    default: return "?";
  }
}

// The first check the request fails, in start()'s order: kTooLong for a prompt past ctx_limit, kRefused for any value no request may
// have (the front-end's own checks keep a client's request from reaching most of them). kTooLong's text is the end of Anthropic's
// "prompt is too long: N tokens > M maximum", the form the front-end's own check uses; the front-end puts the beginning before it.
inline Why check_start(const Ask& a) {
  const int n = (int)a.prompt.size();
  if (n < 1) return refused(fe::kRefused, "empty prompt");
  if (n >= a.ctx_limit)
    return refused(fe::kTooLong, std::to_string(n) + " tokens > " + std::to_string(a.ctx_limit) + " maximum");
  if (a.session_id == 0) return refused(fe::kRefused, "session id 0");
  if (a.max_new_tokens < 1) return refused(fe::kRefused, "max_new_tokens 0");
  if (a.n_stop > a.max_stop) return refused(fe::kRefused, "more than " + std::to_string(a.max_stop) + " stop ids");
  if (!(a.temperature >= 0.f) || !(a.top_p > 0.f && a.top_p <= 1.f)) return refused(fe::kRefused, "bad sampling parameters");
  for (const int32_t t : a.prompt)
    if (t < 0 || t >= a.vocab) return refused(fe::kRefused, "token id out of range");
  for (size_t i = 0, end = 0; i < a.spans.size(); ++i) {  // vision: spans in order, all image ids
    const fe::ImageSpan& s = a.spans[i];
    if (s.rows < 3 || s.start < end || (size_t)s.start + s.rows >= (size_t)n) return refused(fe::kRefused, "bad image span");
    for (uint32_t k = 0; k < s.rows; ++k)
      if ((uint32_t)a.prompt[s.start + k] != fe::kImageTokenId) return refused(fe::kRefused, "image span over a text token");
    end = (size_t)s.start + s.rows;
  }
  return Why{};
}

// A longer window that cannot be made for an admitted request: `no_room` (the pool cannot hold one conversation of it) never will be,
// kTooLong; else the ranks failed to make it for want of device memory, which may pass, kUnavailable.
inline Why window_refused(bool no_room, int positions) {
  if (no_room)
    return refused(fe::kTooLong, "the pool cannot hold one conversation of a window of " + std::to_string(positions) + " positions");
  return refused(fe::kUnavailable, "the engine cannot make the memory a window of " + std::to_string(positions) + " positions needs now");
}

// A request the server's stop ends (kCancelled while the server stops, its client still there: Io::stopping). One that sent no token
// did nothing its client sees and may run after the next start: kUnavailable, with no DoneTail. One that sent tokens ran: it keeps
// kCancelled and its DoneTail (the front-end ends the reply it had begun as one that is not whole).
inline bool stop_unavailable(uint32_t reason, uint32_t sent) { return reason == fe::kCancelled && sent == 0; }

// A pixel request the engine cannot run (admit()): the frame's own refusal (`frame_why`, pixels::parse) and an engine started without an
// image encoder (vision_state 0) are kRefused: no request with images runs here as sent. An encoder whose work area could not be taken
// at the start (vision_state 2) is the server's condition, not the request's: kUnavailable.
inline Why pixel_refused(const std::string& frame_why, int vision_state, const char* no_encoder) {
  if (!frame_why.empty()) return refused(fe::kRefused, frame_why);
  if (vision_state == 0) return refused(fe::kRefused, no_encoder);
  if (vision_state == 2) return refused(fe::kUnavailable, "the image encoder has no work area");
  return Why{};
}

}  // namespace refusal
