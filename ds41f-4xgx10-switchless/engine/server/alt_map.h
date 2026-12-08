// The server's map of a conversation's alternates: (front-end session id, factor) -> the key of the session that holds the
// conversation at that factor while another entry holds the id (serve.cpp Server::alt_). An alternate that leaves the session map
// (evicted by the store, freed, unused for --keep-days) takes its entry here with it, so the map holds only keys of sessions that
// live and its size follows theirs. Pure, host only: tests/drift_test.cpp.
//
// PICO_OLD_DRIFT (never defined by the engine) builds it without the rule: the entry stays until a request asks for that
// conversation at that factor again, which for most never comes, so the map grows with the alternates ever made.
#pragma once
#include <cstdint>
#include <utility>

namespace altmap {

// The session under `key`, an alternate of conversation `owner` at `factor` (owner 0: a primary, which has no entry), leaves the
// session map. true: its entry was erased. An entry that names another key (the alternate made after this one) stays.
template <class Alt>
inline bool forget(Alt& alt, uint64_t owner, int factor, uint64_t key) {
#ifdef PICO_OLD_DRIFT
  (void)alt, (void)owner, (void)factor, (void)key;
  return false;
#else
  if (!owner) return false;
  const auto a = alt.find({owner, factor});
  if (a == alt.end() || a->second != key) return false;
  alt.erase(a);
  return true;
#endif
}

}  // namespace altmap
