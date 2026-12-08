// server/wait_note.h and the kWait frame (server/frames.h): a request that waits for memory is never ended for waiting, and says so.
//   - the rule: a wait is said when it begins, when its reason's text changes, and every 30 s while it lasts; the request's record
//     (waitnote::note) lines up with it, and the end of the wait reports how long it lasted;
//   - the frame: kWait's layout round trips (kind, seconds, text), only a connection of fe::kVersionWait is sent one, and a connection of
//     that version also reads the prefix frames (DoneTail, kFlagPrefix) as one of kVersionPrefix does.
// Built twice: with -DPICO_OLD_RULES (the rule without its repeats: a wait is said once; every connection gets the frame) the cases marked
// "red" fail; without it every case passes. Host only: no engine, no GPU.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../frames.h"
#include "../wait_note.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  using waitnote::Said;
  // ---- the rule
  check(waitnote::say(100, 100, 0, false), "it is said when the wait begins (nothing said yet)");
  check(!waitnote::say(100, 0, 0, false), "a request that does not wait says nothing");
  check(!waitnote::say(110, 100, 100, false), "10 s on with the same reason: quiet");
  check(waitnote::say(131, 100, 100, false), "red: 31 s after its last line the same reason is said again (still waits)");
  check(waitnote::say(105, 100, 100, true), "red: a reason whose text changed is said at once");
  check(!waitnote::say(129.9, 100, 100, false) && waitnote::say(130, 100, 100, false), "the 30 s edge: not at 29.9 s, at 30 s");
  check(waitnote::say(160, 100, 130, false) && !waitnote::say(159, 100, 130, false), "the repeat counts from the last line, not from the start");
  check(waitnote::same_reason("have 395 of 1024 numbers; the imager is making it", "have 982 of 1,024 numbers; the imager is making it"),
        "red: a reason whose only change is its counts is the same reason (no line every pass on a busy pool)");
  check(!waitnote::same_reason("have 395 of 1024 numbers", "a running request holds number 6801"), "a reason whose words changed is a new reason");

  // ---- the record along a wait of 95 s: lines at 0, 30, 60, 90 and none between
  waitnote::Rec r;
  check(!r.waits(), "a request that never waited holds no wait");
  int said = 0, still = 0;
  const std::string why = "the window of factor 32 waits for a running request";
  for (int t = 0; t <= 95; ++t) {
    const Said s = waitnote::note(r, fe::kWaitWindow, why, 1000.0 + t);
    said += s == Said::Began, still += s == Said::Still;
  }
  check(r.waits() && r.kind == fe::kWaitWindow && r.since == 1000.0, "the wait is held with its kind and its start");
  check(said == 1, "it began once");
  check(still == 3, "red: it was said again at 30, 60 and 90 s (three repeat lines in 95 s)");
  check(r.text == why, "the reason said is kept");
  {  // the same wait seen again with another reason, and then another kind
    const Said s = waitnote::note(r, fe::kWaitWindow, "a tenant's change is in flight", 1096.0);
    check(s == Said::Still && r.text == "a tenant's change is in flight", "red: a changed reason is said at once, and kept");
    const Said k = waitnote::note(r, fe::kWaitSlot, "a tenant's change is in flight", 1097.0);
    check(k == Said::Still && r.kind == fe::kWaitSlot && r.since == 1000.0, "red: a changed kind is said at once; the wait's start stays");
  }
  uint32_t kind = 99;
  double secs = -1;
  check(waitnote::end(r, 1100.0, &kind, &secs) && kind == fe::kWaitSlot && secs == 100.0, "its end reports the kind and the 100 s it lasted");
  check(!r.waits() && !waitnote::end(r, 1101.0, &kind, &secs), "and clears it: a second end reports nothing");
  check(std::string(waitnote::kind_name(fe::kWaitWindow)) == "window" && std::string(waitnote::kind_name(fe::kWaitPool)) == "pool" &&
            std::string(waitnote::kind_name(fe::kWaitSlot)) == "slot" && std::string(waitnote::kind_name(fe::kWaitParked)) == "parked",
        "the kinds' words for the log");

  // ---- the frame
  const std::string text = "the window of factor 32 waits: number 4097 has no name";
  for (const uint32_t ver : {fe::kVersionWait}) {
    const std::vector<char> b = frames::wait_frame(ver, 77, fe::kWaitWindow, 61, text);
    fe::FrameHeader fh{};
    fe::Wait w{};
    check(b.size() == sizeof fh + sizeof w + text.size(), "the frame is the header, the 24-byte struct and the text");
    std::memcpy(&fh, b.data(), sizeof fh);
    std::memcpy(&w, b.data() + sizeof fh, sizeof w);
    check(fh.type == fe::kWait && fh.type == 0x86 && fh.size == sizeof w + text.size() && fh.reserved == 0, "type 0x86, the size counts the payload");
    check(w.req_id == 77 && w.kind == fe::kWaitWindow && w.seconds == 61 && w.text_len == text.size() && w.reserved == 0, "request, kind, seconds, text length");
    check(std::string(b.data() + sizeof fh + sizeof w, w.text_len) == text, "the text");
  }
  {
    const std::vector<char> e = frames::wait_frame(fe::kVersionWait, 77, fe::kWaitNone, 100, "");
    fe::Wait w{};
    std::memcpy(&w, e.data() + sizeof(fe::FrameHeader), sizeof w);
    check(e.size() == sizeof(fe::FrameHeader) + sizeof w && w.kind == fe::kWaitNone && w.seconds == 100 && w.text_len == 0, "the end of a wait: kind none, no text");
  }
  check(fe::kVersionWait == fe::kVersionPrefix + 1 && fe::kVersionWait == 6, "the version is 6, the next after the prefix's 5");
  check(frames::wait_frame(fe::kVersion, 77, fe::kWaitWindow, 1, text).empty(), "red: a connection of version 4 is sent no kWait frame");
  check(frames::wait_frame(fe::kVersionPrefix, 77, fe::kWaitWindow, 1, text).empty(), "red: a connection of version 5 is sent no kWait frame");

  // ---- the versions
  check(frames::version_ok(fe::kVersion) && frames::version_ok(fe::kVersionPrefix) && frames::version_ok(fe::kVersionWait) &&
            frames::version_ok(fe::kVersionRefuse) && !frames::version_ok(8) && !frames::version_ok(3),
        "the engine accepts versions 4 to 7 at HELLO");
  {  // a connection of version 6 sends kFlagPrefix and gets the DoneTail as one of version 5 does
    fe::SubmitHeader h{};
    h.flags = fe::kFlagPrefix, h.n_prompt = 3;
    fe::SubmitPrefix px{0xfeed, 700, 0};
    std::vector<char> pre(sizeof h + sizeof px + 12);
    std::memcpy(pre.data(), &h, sizeof h);
    std::memcpy(pre.data() + sizeof h, &px, sizeof px);
    fe::SubmitHeader gh{};
    fe::SubmitPrefix gp{};
    size_t base = 0;
    check(frames::parse_submit_head(pre.data(), pre.size(), fe::kVersionWait, &gh, &gp, &base) && gp.epoch == 0xfeed && gp.n_prefix == 700,
          "a connection of version 6 may send kFlagPrefix");
    check(!frames::parse_submit_head(pre.data(), pre.size(), fe::kVersion, &gh, &gp, &base), "red: a connection of version 4 may not");
    fe::DoneHeader d{};
    fe::DoneTail tail{5, 9, 0};
    const std::vector<char> v6 = frames::done_frame(fe::kVersionWait, d, &tail, "");
    const std::vector<char> v5 = frames::done_frame(fe::kVersionPrefix, d, &tail, "");
    const std::vector<char> v4 = frames::done_frame(fe::kVersion, d, &tail, "");
    check(v6.size() == v5.size() && v6.size() == v4.size() + sizeof tail, "red: a DONE on version 6 carries the tail as on version 5; on version 4 it does not");
  }
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
