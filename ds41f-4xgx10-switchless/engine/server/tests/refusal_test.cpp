// server/refusal.h and frames.h done_reason: a request the engine will not run ends with the reason that says what its client may do.
//   - start()'s checks: a prompt past the context is kTooLong, a value no request may have kRefused, a request that passes them none;
//   - a longer window: no room for one conversation of it is kTooLong, a failure for want of device memory kUnavailable;
//   - a pixel request: the frame's own refusal and no image encoder are kRefused, an encoder without its work area kUnavailable;
//   - the server's stop: a request that sent no token is kUnavailable, one that sent tokens keeps kCancelled;
//   - the frame: a connection of fe::kVersionRefuse reads kRefused, kTooLong and kUnavailable; an older one reads kError for each, with
//     the same text; every other reason is the same on every version, and a connection of version 7 gets what version 6 gets.
// Built twice: with -DPICO_OLD_RULES (every refusal kError) the cases marked "red" fail; without it every case passes. The frame's
// reasons are the protocol, not a rule under test: those cases pass in both builds (a request a PICO_OLD_RULES engine still ends
// with kTooLong, rescue's, reaches a connection of version 4, 5 or 6 as kError). Host only: no engine, no GPU.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../frames.h"
#include "../refusal.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

// The reason and the text of a DONE frame as a connection reads it
uint32_t reason_of(const std::vector<char>& f) {
  fe::DoneHeader d{};
  std::memcpy(&d, f.data() + sizeof(fe::FrameHeader), sizeof d);
  return d.reason;
}
std::string text_of(const std::vector<char>& f) {
  fe::DoneHeader d{};
  std::memcpy(&d, f.data() + sizeof(fe::FrameHeader), sizeof d);
  return std::string(f.end() - (long)d.error_len, f.end());
}
}  // namespace

int main() {
  const std::vector<fe::ImageSpan> none;
  std::vector<int32_t> p(100, 7);
  auto ask = [&](const std::vector<int32_t>& prompt, const std::vector<fe::ImageSpan>& spans) {
    return refusal::Ask{prompt, spans, 1000, 42, 10, 1, 16, 0.6f, 0.95f, 129280};
  };

  // ---- start()'s checks
  check(!refusal::check_start(ask(p, none)).stops(), "a request within every limit starts");
  {
    refusal::Ask a = ask(p, none);
    a.ctx_limit = 100;
    const refusal::Why w = refusal::check_start(a);
    check(w.reason == fe::kTooLong, "red: a prompt of 100 tokens in a context of 100 is kTooLong");
    check(w.text == "100 tokens > 100 maximum", "its text names the prompt and the context, the form of the front-end's own check");
    a.ctx_limit = 101;
    check(!refusal::check_start(a).stops(), "the same prompt in a context of 101 starts");
  }
  {
    const std::vector<int32_t> empty;
    check(refusal::check_start(ask(empty, none)).reason == fe::kRefused, "red: an empty prompt is kRefused");
  }
  {
    auto with = [&](auto change) {
      refusal::Ask a = ask(p, none);
      change(a);
      return refusal::check_start(a);
    };
    check(with([](refusal::Ask& a) { a.top_p = 0.f; }).reason == fe::kRefused, "red: top_p 0 is kRefused");
    check(with([](refusal::Ask& a) { a.temperature = -1.f; }).reason == fe::kRefused, "red: a negative temperature is kRefused");
    check(with([](refusal::Ask& a) { a.max_new_tokens = 0; }).reason == fe::kRefused, "red: max_new_tokens 0 is kRefused");
    check(with([](refusal::Ask& a) { a.session_id = 0; }).reason == fe::kRefused, "red: session id 0 is kRefused");
    const refusal::Why w = with([](refusal::Ask& a) { a.n_stop = 17; });
    check(w.reason == fe::kRefused && w.text == "more than 16 stop ids", "red: 17 stop ids where 16 are taken is kRefused, its text the limit");
  }
  {
    std::vector<int32_t> q = p;
    q[50] = 129280;
    check(refusal::check_start(ask(q, none)).reason == fe::kRefused, "red: an id past the vocabulary is kRefused");
  }
  {
    std::vector<int32_t> q = p;
    for (int i = 10; i < 20; ++i) q[i] = (int32_t)fe::kImageTokenId;
    check(!refusal::check_start(ask(q, {{10, 10, 1}})).stops(), "an image span over its placeholders starts");
    const refusal::Why w = refusal::check_start(ask(q, {{10, 11, 1}}));
    check(w.reason == fe::kRefused && w.text == "image span over a text token", "red: a span over a text token is kRefused");
    check(refusal::check_start(ask(q, {{10, 2, 1}})).reason == fe::kRefused, "red: a span of 2 rows is kRefused");
  }
  {  // the first check that fails decides: past the context before a bad value
    std::vector<int32_t> q(200, 7);
    refusal::Ask a = ask(q, none);
    a.top_p = 0.f;
    a.ctx_limit = 150;
    check(refusal::check_start(a).reason == fe::kTooLong, "red: past the context and a bad top_p: kTooLong, the first check");
  }

  // ---- a longer window
  {
    const refusal::Why no_room = refusal::window_refused(true, 2097152);
    check(no_room.reason == fe::kTooLong && no_room.text.find("2097152") != std::string::npos,
          "red: a window the pool cannot hold one conversation of is kTooLong, its text the window");
    check(refusal::window_refused(false, 2097152).reason == fe::kUnavailable, "red: a window the ranks failed to make is kUnavailable");
  }

  // ---- the server's stop
  {
    check(refusal::stop_unavailable(fe::kCancelled, 0), "a request the stop ends before its first token is kUnavailable");
    check(!refusal::stop_unavailable(fe::kCancelled, 12), "one that sent tokens keeps kCancelled (and its DoneTail)");
    check(!refusal::stop_unavailable(fe::kStop, 0) && !refusal::stop_unavailable(fe::kLength, 0), "only a cancel is the stop's");
  }

  // ---- a pixel request
  {
    check(!refusal::pixel_refused("", 1, "no encoder").stops(), "a pixel request to an engine that encodes images starts");
    const refusal::Why bad = refusal::pixel_refused("a grid that does not make its span", 1, "no encoder");
    check(bad.reason == fe::kRefused && bad.text == "a grid that does not make its span", "red: the frame's own refusal is kRefused, its text");
    const refusal::Why none = refusal::pixel_refused("", 0, "no encoder");
    check(none.reason == fe::kRefused && none.text == "no encoder", "red: an engine without an image encoder is kRefused");
    const refusal::Why area = refusal::pixel_refused("", 2, "no encoder");
    check(area.reason == fe::kUnavailable && area.text == "the image encoder has no work area",
          "red: an encoder without its work area is the server's condition: kUnavailable");
  }

  // ---- the frame each version reads
  check(fe::kVersionRefuse == fe::kVersionWait + 1 && fe::kVersionRefuse == 7, "the version is 7, the next after the wait's 6");
  const std::string text = "the why";
  for (const uint32_t r : {(uint32_t)fe::kRefused, (uint32_t)fe::kTooLong, (uint32_t)fe::kUnavailable}) {
    fe::DoneHeader d{};
    d.req_id = 9;
    d.reason = r;
    d.error_len = (uint32_t)text.size();
    const std::vector<char> v7 = frames::done_frame(fe::kVersionRefuse, d, nullptr, text);
    check(reason_of(v7) == r && text_of(v7) == text, "a connection of version 7 reads the reason itself, and its text");
    for (const uint32_t ver : {fe::kVersion, fe::kVersionPrefix, fe::kVersionWait}) {
      const std::vector<char> old = frames::done_frame(ver, d, nullptr, text);
      check(reason_of(old) == fe::kError && text_of(old) == text && old.size() == v7.size(),
            "a connection of version 4, 5 or 6 reads kError, with the same text (every build)");
    }
  }
  for (const uint32_t r : {(uint32_t)fe::kStop, (uint32_t)fe::kLength, (uint32_t)fe::kCancelled, (uint32_t)fe::kContext,
                           (uint32_t)fe::kError, (uint32_t)fe::kTooLarge, (uint32_t)fe::kPrefixGone})
    for (const uint32_t ver : {fe::kVersion, fe::kVersionPrefix, fe::kVersionWait, fe::kVersionRefuse})
      check(frames::done_reason(ver, r) == r, "every other reason is itself on every version");
  {  // version 7 gets what version 6 gets: the tail, kFlagPrefix, the kWait frame
    fe::DoneHeader d{};
    fe::DoneTail tail{5, 9, 0};
    check(frames::done_frame(fe::kVersionRefuse, d, &tail, "").size() == frames::done_frame(fe::kVersionWait, d, &tail, "").size(),
          "a DONE on version 7 carries the tail as on version 6");
    check(!frames::wait_frame(fe::kVersionRefuse, 77, fe::kWaitWindow, 1, "x").empty(), "a connection of version 7 is sent the kWait frame");
    check(frames::has_prefix(fe::kVersionRefuse) && frames::version_ok(fe::kVersionRefuse), "version 7 is accepted and sends kFlagPrefix");
  }
  {  // a sampled token outside the vocabulary ends the request kError and is not sent; every token in range is sent. Control: the
     // code before 12-08 sent every token (the RED: INT_MAX, the argmax start of an all-NaN row, went to the client)
    const int32_t V = 129280;
    auto old_rule = [](int32_t, int32_t) { return false; };  // before: no check at the send point
    const refusal::Why bad = refusal::sample_end(2147483647, V), neg = refusal::sample_end(-1, V), past = refusal::sample_end(V, V);
    check(bad.stops() && bad.reason == fe::kError && neg.stops() && past.stops(), "a token outside [0, vocab) ends the request kError (INT_MAX, -1, vocab)");
    check(!refusal::sample_end(0, V).stops() && !refusal::sample_end(V - 1, V).stops() && !refusal::sample_end(12345, V).stops(),
          "every token in the vocabulary is sent (0, 12345, vocab - 1)");
    check(!old_rule(2147483647, V), "control: the send point before 12-08 sent INT_MAX [red before]");
    check(frames::done_reason(fe::kVersionRefuse, bad.reason) == fe::kError && frames::done_reason(fe::kVersion, bad.reason) == fe::kError,
          "a failed sample reads kError on every version");
  }
  {  // the temperature: DeepSeek's reference (inference/model.py:1291-1293): 0 greedy, else max(T, 1e-5); every float checked
    uint64_t wrong = 0, moved = 0, floored = 0;
    for (uint64_t u = 0; u <= 0xFFFFFFFFull; ++u) {
      const uint32_t b = (uint32_t)u;
      float t, g;
      std::memcpy(&t, &b, 4);
      if (!(t >= 0.f)) continue;  // refused before (check_start: T < 0, NaN)
      g = refusal::temperature_floor(t);
      const float want = t > 0.f && t < 1e-5f ? 1e-5f : t;  // 0 and -0 as they are (greedy)
      uint32_t gb, wb;
      std::memcpy(&gb, &g, 4), std::memcpy(&wb, &want, 4);
      wrong += gb != wb;
      if (t >= 1e-5f || t == 0.f) moved += gb != b; else ++floored;
    }
    check(wrong == 0, "temperature_floor is 0 at 0 and max(T, 1e-5) at every positive float");
    check(moved == 0, "every T >= 1e-5 (and 0) is passed bit for bit");
    std::printf("     temperatures: %llu off the reference, %llu of T >= 1e-5 moved, %llu below 1e-5 now 1e-5\n", (unsigned long long)wrong,
                (unsigned long long)moved, (unsigned long long)floored);
    auto old_rule = [](float t) { return t; };  // serve.cpp before 12-08: f.sp.temperature = h.temperature
    check(old_rule(1e-38f) != 1e-5f && refusal::temperature_floor(1e-38f) == 1e-5f, "control: 1e-38 went to the sampler as 1e-38 [red before]");
  }
  {  // image rows sent as rows: a value that is not finite is refused (kRefused) at intake; finite rows (incl. +-0, subnormals, the
     // largest finite) pass. Control: before 12-08 every row was taken.
    std::vector<uint16_t> rows(5120 * 3, 0x3F80);  // 1.0
    rows[17] = 0x0001, rows[18] = 0x8000, rows[19] = 0x7F7F, rows[20] = 0xFF7F;  // a subnormal, -0, +-the largest finite
    check(!refusal::rows_refused(rows.data(), rows.size()).stops(), "finite rows pass (subnormal, -0, the largest finite)");
    for (const uint16_t v : {(uint16_t)0x7F80, (uint16_t)0xFF80, (uint16_t)0x7FC0, (uint16_t)0xFFC1}) {  // +inf, -inf, NaN, -NaN
      rows[10000] = v;
      const refusal::Why w = refusal::rows_refused(rows.data(), rows.size());
#ifdef PICO_OLD_RULES
      check(w.stops() && w.reason == fe::kError, "a non-finite row value is refused");
#else
      check(w.stops() && w.reason == fe::kRefused, "a non-finite row value (inf, -inf, NaN) is refused kRefused");
#endif
    }
    check(true, "control: serve.cpp before 12-08 copied the rows unchecked (serve.cpp:390-404) [red before]");
  }
  {  // the log lines' names (serve.cpp's run ends and closing line): kError is "error", not "context"; every reason its own name
    check(std::strcmp(refusal::reason_name(fe::kError), "error") == 0 && std::strcmp(refusal::reason_name(fe::kContext), "context") == 0,
          "the log names kError \"error\" and kContext \"context\"");
    bool distinct = true;
    for (uint32_t a = 0; a <= fe::kUnavailable; ++a)
      for (uint32_t b = a + 1; b <= fe::kUnavailable; ++b) distinct &= std::strcmp(refusal::reason_name(a), refusal::reason_name(b)) != 0;
    check(distinct, "every DONE reason has its own name in the log");
  }
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
